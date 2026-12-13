//! Canonical CPU D4, D4S, and revD4 dispersion engine.
//!
//! Supports both self-consistent (charge-coupled) evaluation for tight-binding
//! and standalone EEQ2019 evaluation with full analytical charge-response
//! gradients and virials.

#![allow(missing_docs)]

use std::borrow::Cow;

mod atm;
mod atm_neighbors;
mod curvature;
mod pair;
mod rev_factor;
use pair::PairCache;
use rev_factor::RevD4Factors;

use mctc::env::Real;
use mctc::io::Structure;
use ndarray::{Array1, Array2, Array3, Array4, ArrayView2, ArrayViewMut2, Axis};

use crate::d4::error::{Error, Result};

#[inline(always)]
fn row_major(row: usize, col: usize, ncols: usize) -> usize {
    row * ncols + col
}

#[inline]
fn env_flag_set(name: &str) -> bool {
    #[cfg(not(target_arch = "wasm32"))]
    {
        std::env::var_os(name).is_some()
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _ = name;
        false
    }
}

#[cfg(test)]
thread_local! {
    static D4_NONSC_ATOMWISE_ENERGY_CALLS: std::cell::Cell<usize> =
        const { std::cell::Cell::new(0) };
    static D4_NONSC_DERIVATIVE_CALLS: std::cell::Cell<usize> =
        const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub fn reset_d4_nonsc_call_counts_for_tests() {
    D4_NONSC_ATOMWISE_ENERGY_CALLS.with(|calls| calls.set(0));
    D4_NONSC_DERIVATIVE_CALLS.with(|calls| calls.set(0));
}

#[cfg(test)]
pub fn d4_nonsc_atomwise_energy_call_count_for_tests() -> usize {
    D4_NONSC_ATOMWISE_ENERGY_CALLS.with(std::cell::Cell::get)
}

#[cfg(test)]
pub fn d4_nonsc_derivative_call_count_for_tests() -> usize {
    D4_NONSC_DERIVATIVE_CALLS.with(std::cell::Cell::get)
}

pub use crate::d4::charges::{solve_eeq2019_charges, solve_eeq_charges};
pub use crate::d4::damping::RationalDampingParameters;
pub use crate::d4::dispersion::RealspaceCutoff;
pub use crate::d4::model::DispersionModel;
pub use crate::d4::model::{dzeta, weight_cn, zeta, D4Model, D4QMod, D4SModel};
pub use crate::d4::ncoord::{get_coordination_number, get_coordination_number_d4};
pub use crate::d4::RevD4Model;

/// GFN2-xTB rational D4 damping parameters.
pub const GFN2_D4_DAMPING: RationalDampingParameters = RationalDampingParameters::GFN2_XTB;

/// Current-release g-xTB D4S-rev screened-damping C6 scale.
pub const GXTB_D4_S6: Real = 1.0;
/// Current-release g-xTB D4S-rev screened-damping C8 scale.
pub const GXTB_D4_S8: Real = 0.0;
/// Current-release g-xTB screened-damping linear radius coefficient.
pub const GXTB_D4_A1: Real = 0.0;
/// Current-release g-xTB screened-damping radius shift.
pub const GXTB_D4_A2: Real = 8.530_249_686_8;
/// Current-release g-xTB D4S-rev three-body scale.
pub const GXTB_D4_S9: Real = 1.826_410_691;
/// Current-release g-xTB screened-damping error-function steepness.
pub const GXTB_D4_SCREENING_BETA: Real = 0.539_521_924_2;
/// Current-release g-xTB screened-damping reference-radius scale.
pub const GXTB_D4_SCREENING_RS: Real = 0.654;
/// Current-release g-xTB dispersion damping exponent.
pub const GXTB_D4_ALP: Real = 16.0;
/// Current-release g-xTB dispersion coordination-number cutoff.
pub const GXTB_D4_CUTOFF_CN: Real = 30.0;
/// Current-release g-xTB dispersion two-body cutoff.
pub const GXTB_D4_CUTOFF_DISP2: Real = 50.0;
/// Current-release g-xTB dispersion three-body cutoff.
pub const GXTB_D4_CUTOFF_DISP3: Real = 25.0;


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
    /// Lazy derivative of coordination number w.r.t. positions [3, nat, nat]
    /// (empty on normal energy/gradient/SCF paths; only populated for explicit audit snapshots).
    pub dcndr: Array3<Real>,
    /// Lazy derivative of coordination number w.r.t. lattice [3, 3, nat]
    /// (empty on normal energy/gradient/SCF paths; only populated for explicit audit snapshots).
    pub dcnd_l: Array3<Real>,
    /// Dense dispersion matrix [mref, nat, mref, nat].
    ///
    /// Only required for multi-coupling D4S. Standard GFN2-D4 (`ncoup == 1`)
    /// uses `pair_cache` instead to avoid storing dense `N x N` or 4-D tensors.
    pub dispmat: Option<Array4<Real>>,
    /// Charge-separated revised-D4 pair operator; reference axes are never expanded.
    rev_factor: Option<RevD4Factors>,
    /// Compact CSR two-body pair cache (active pairs only, with optional
    /// symmetric sparse adjacency for standard-D4 SCF matvec).
    pair_cache: Option<PairCache>,
    /// Reusable standard-D4 species contraction scratch `[nat * mref]` (atom-major).
    disp_contract_flat: Vec<Real>,
    /// D4-model element index per atom, refreshed during geometry update.
    pub element_indices: Vec<usize>,
    /// Atom indices grouped by D4-model element index.
    pub species_atoms: Vec<Vec<usize>>,
    /// Exact nonzero atom-pair blocks of the dense multi-coupling tensor.
    pub active_dispersion_partners: Vec<Vec<usize>>,
    /// Lattice translations used for the two-body dispersion pair traversal.
    pub disp_lattice_points: Option<Array2<Real>>,
    /// Cached Cartesian positions (Bohr) for on-the-fly CN chain rule.
    positions: Vec<[Real; 3]>,
    /// Cached CN lattice translation vectors for on-the-fly CN chain rule.
    cn_lattice_points: Vec<[Real; 3]>,
    /// Flat contiguous potential vectors `[nat * mref]` (atom-major) for `ncoup == 1`.
    pub vvec: Option<Vec<Real>>,
    /// Flat contiguous weighted references `[nat * mref]` (atom-major) for `ncoup == 1`.
    gw_flat: Vec<Real>,
    /// Flat contiguous CN derivative of weighted references `[nat * mref]` for `ncoup == 1`.
    dgwdcn_flat: Vec<Real>,
    /// Flat contiguous charge derivative of weighted references `[nat * mref]` for `ncoup == 1`.
    dgwdq_flat: Vec<Real>,
    /// Weighted references `[mref, nat, ncoup]` (only for multi-coupling `ncoup > 1` D4S).
    pub gwvec: Option<Array3<Real>>,
    /// Derivative of weighted references w.r.t. charge `[mref, nat, ncoup]` (only for `ncoup > 1` D4S).
    pub dgwdq: Option<Array3<Real>>,
    /// Debug-only counter for D4 SCF potential calls
    pub debug_potential_calls: usize,

    //========================================================================
    // SCC Iteration Cache - avoids recomputation for same charge vector
    //========================================================================
    /// The charge vector that produced the cached state (pub for testing)
    pub cached_q: Option<Vec<Real>>,
    /// Whether `gwvec` matches the current `cached_q` (multi-coupling / dense paths)
    pub cached_weights_valid: bool,
    /// Whether `gw_flat` matches the current `cached_q` (standard D4 `ncoup == 1`)
    cached_gw_flat_valid: bool,
    /// Whether `dgwdq_flat` matches the current `cached_q` (standard D4 `ncoup == 1`)
    cached_dgwdq_valid: bool,
    /// Whether `dgwdcn_flat` matches the current `cached_q` (standard D4 `ncoup == 1`)
    cached_dgwdcn_valid: bool,
    /// Cached gwdcn for current q (only for multi-coupling `ncoup > 1` D4S)
    pub cached_gwdcn: Option<Array3<Real>>,
    /// Cached C6 matrix (only for `RevD4Factors` / multi-coupling `ncoup > 1` D4S)
    pub cached_c6: Option<Array2<Real>>,
    /// Cached dc6/dcn (only for `RevD4Factors` / multi-coupling `ncoup > 1` D4S)
    pub cached_dc6dcn: Option<Array2<Real>>,
    /// Cached dc6/dq (only for `RevD4Factors` / multi-coupling `ncoup > 1` D4S)
    pub cached_dc6dq: Option<Array2<Real>>,
    /// Whether `gwdcn`/`dgwdq` match the current `cached_q` (multi-coupling D4S)
    pub cached_weight_derivatives_valid: bool,
    /// Whether the cached derivative-side SCC state matches `cached_q`
    pub cached_gradient_state_valid: bool,
    /// Whether `vvec` stores the full cached `D * gw` product for `cached_q`
    pub cached_full_vvec_valid: bool,
    /// Self-consistent two-body energy for `cached_q`.
    pub cached_scf_energy: Option<Real>,
    /// Atom-resolved self-consistent potential for `cached_q`.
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
#[derive(Debug, Clone, PartialEq)]
pub struct GxtbD4SRevResidentF32 {
    pub kernel_matrix: Vec<f32>,
    /// Per atom `[a, b, c, d]` for `N(q) = a + b*tanh(c*q + d)`.
    pub charge_parameters: Vec<[f32; 4]>,
    /// Immutable species-compressed reference owner for direct response WGSL.
    pub direct_atom_species: Vec<u32>,
    /// Geometry CN from the exact D4S-rev scalar owner (erf, without EN weights).
    pub direct_coordination_numbers: Vec<f32>,
    pub direct_atom_r4r2: Vec<f32>,
    pub direct_species: Vec<[u32; 4]>,
    pub direct_species_charge: Vec<[f32; 4]>,
    pub direct_references: Vec<[f32; 4]>,
    pub direct_wf: Vec<f32>,
    pub direct_reference_c6: Vec<f32>,
    pub direct_max_reference_count: u32,
    /// `[s6,s8,a1,a2]`, `[beta,rs,s9,alp]`, `[disp2,disp3,width2,width3]`.
    pub direct_pair_damping: [f32; 4],
    pub direct_atm_damping: [f32; 4],
    pub direct_cutoffs: [f32; 4],
    pub atm_c6: Vec<f32>,
    /// Cartesian position in bohr and the element's r4/r2 factor.
    pub atm_atoms: Vec<[f32; 4]>,
    /// `[cutoff_squared, s9, a1, a2]` and `[beta, rs, alp/3, screened]`.
    pub atm_damping: [f32; 4],
    pub atm_screening: [f32; 4],
    /// Geometry-only periodic ATM from the maintained complete image sum.
    pub periodic_atm: Option<Vec<Real>>,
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
            dcndr: Array3::zeros((0, 0, 0)),
            dcnd_l: Array3::zeros((0, 0, 0)),
            dispmat: None,
            rev_factor: None,
            pair_cache: None,
            disp_contract_flat: Vec::new(),
            element_indices: Vec::new(),
            species_atoms: Vec::new(),
            active_dispersion_partners: Vec::new(),
            disp_lattice_points: None,
            positions: Vec::new(),
            cn_lattice_points: Vec::new(),
            vvec: None,
            gw_flat: Vec::new(),
            dgwdcn_flat: Vec::new(),
            dgwdq_flat: Vec::new(),
            gwvec: None,
            dgwdq: None,
            debug_potential_calls: 0,
            cached_q: None,
            cached_weights_valid: false,
            cached_gw_flat_valid: false,
            cached_dgwdq_valid: false,
            cached_dgwdcn_valid: false,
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

    fn element_indices_for(&self, nat: usize) -> Result<&[usize]> {
        if self.element_indices.len() != nat {
            return Err(Error::InvalidInput(format!(
                "D4 element-index cache has {} entries, expected {nat}; refresh the dispersion cache",
                self.element_indices.len()
            )));
        }
        Ok(self.element_indices.as_slice())
    }

    fn species_atoms_for(&self, nspecies: usize) -> Result<&[Vec<usize>]> {
        if self.species_atoms.len() != nspecies {
            return Err(Error::InvalidInput(format!(
                "D4 species cache has {} entries, expected {nspecies}; refresh the dispersion cache",
                self.species_atoms.len()
            )));
        }
        Ok(self.species_atoms.as_slice())
    }

    /// Invalidate the charge-keyed cache when charges change
    fn invalidate_q_cache(&mut self) {
        self.cached_q = None;
        self.cached_weights_valid = false;
        self.cached_gw_flat_valid = false;
        self.cached_dgwdq_valid = false;
        self.cached_dgwdcn_valid = false;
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
    /// Derivative, C6, and standard-D4 matvec buffers are allocated lazily by
    /// the paths that consume them rather than by every geometry update.
    pub fn ensure_allocated(&mut self, mref: usize, nat: usize, ncoup: usize) {
        if ncoup == 1 {
            let flat_len = nat * mref;
            if self.disp_contract_flat.len() != flat_len {
                self.disp_contract_flat.resize(flat_len, 0.0);
                self.cached_full_vvec_valid = false;
            }
            // Free dense multi-coupling tensors on the standard D4 path.
            self.dispmat = None;
            self.gwvec = None;
            self.dgwdq = None;
            self.cached_gwdcn = None;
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
            self.disp_contract_flat.clear();
            self.gw_flat.clear();
            self.dgwdcn_flat.clear();
            self.dgwdq_flat.clear();
            self.vvec = None;
            if self
                .gwvec
                .as_ref()
                .map(|a| a.shape() != [mref, nat, ncoup])
                .unwrap_or(true)
            {
                self.gwvec = Some(Array3::zeros((mref, nat, ncoup)));
                self.cached_full_vvec_valid = false;
            }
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
        let len = nat * mref;
        if self.vvec.as_ref().map(|v| v.len() != len).unwrap_or(true) {
            self.vvec = Some(vec![0.0; len]);
            self.cached_full_vvec_valid = false;
        }
    }
}

impl DispersionCache {
    /// Ensure flat contiguous per-atom reference weights (and independently
    /// optional `dgwdcn` / `dgwdq`) are up to date for standard D4 (`ncoup == 1`).
    fn ensure_standard_flat_weights(
        &mut self,
        standard: &D4Model,
        q: &[Real],
        need_dgwdcn: bool,
        need_dgwdq: bool,
    ) -> Result<()> {
        let nat = self.cn.len();
        let mref = standard.max_reference_count();
        if self.element_indices.len() != nat {
            return Err(Error::InvalidInput(format!(
                "D4 element-index cache has {} entries, expected {nat}; refresh the dispersion cache",
                self.element_indices.len()
            )));
        }
        if !self.q_matches_cache(q) {
            self.invalidate_q_cache();
            self.cached_q = Some(q.to_vec());
        }
        let len = nat * mref;
        let compute_gw = !self.cached_gw_flat_valid || self.gw_flat.len() != len;
        let compute_dcn =
            need_dgwdcn && (!self.cached_dgwdcn_valid || self.dgwdcn_flat.len() != len);
        let compute_dq = need_dgwdq && (!self.cached_dgwdq_valid || self.dgwdq_flat.len() != len);

        if !compute_gw && !compute_dcn && !compute_dq {
            return Ok(());
        }

        if self.gw_flat.len() != len {
            self.gw_flat.resize(len, 0.0);
        }
        if compute_dcn && self.dgwdcn_flat.len() != len {
            self.dgwdcn_flat.resize(len, 0.0);
        }
        if compute_dq && self.dgwdq_flat.len() != len {
            self.dgwdq_flat.resize(len, 0.0);
        }

        if compute_gw {
            self.cached_full_vvec_valid = false;
        }

        standard.weight_references_flat(
            &self.element_indices,
            &self.cn,
            q,
            &mut self.gw_flat,
            compute_dcn.then_some(self.dgwdcn_flat.as_mut_slice()),
            compute_dq.then_some(self.dgwdq_flat.as_mut_slice()),
        );

        self.cached_gw_flat_valid = true;
        if compute_dcn {
            self.cached_dgwdcn_valid = true;
        }
        if compute_dq {
            self.cached_dgwdq_valid = true;
        }
        self.last_ncoup = 1;
        Ok(())
    }

    /// Ensure weighted reference coefficients are present for `q` (multi-coupling `ncoup > 1`
    /// or explicit dense debug paths).
    fn ensure_weight_state(
        &mut self,
        model: &D4DispersionModel,
        structure: &Structure,
        q: &[Real],
        derivatives: bool,
    ) -> bool {
        let nat = structure.natoms;
        let mref = model.max_reference_count();
        let ncoup = model.ncoup();

        if !self.q_matches_cache(q) {
            self.invalidate_q_cache();
            self.cached_q = Some(q.to_vec());
        }
        if self
            .gwvec
            .as_ref()
            .map(|a| a.shape() != [mref, nat, ncoup])
            .unwrap_or(true)
        {
            self.gwvec = Some(Array3::zeros((mref, nat, ncoup)));
            self.cached_weights_valid = false;
            self.cached_full_vvec_valid = false;
        }
        if derivatives {
            self.ensure_weight_derivatives_allocated(mref, nat, ncoup);
        }

        if self.cached_weights_valid
            && (!derivatives || self.cached_weight_derivatives_valid)
            && self.gwvec.is_some()
        {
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
            model.fill_reference_weights(structure, &self.cn, q, gwvec, Some(gwdcn), Some(dgwdq));
            self.cached_weight_derivatives_valid = true;
        } else {
            model.fill_reference_weights(structure, &self.cn, q, gwvec, None, None);
        }

        self.cached_weights_valid = true;
        false
    }

    /// Ensure the full derivative-side D4 state (dense `c6`/`dc6dcn`/`dc6dq`) is
    /// computed for `q` (used by `RevD4Factors`, multi-coupling D4S, and debug paths).
    fn ensure_q_state(
        &mut self,
        model: &D4DispersionModel,
        structure: &Structure,
        q: &[Real],
    ) -> bool {
        let nat = structure.natoms;

        if self.cached_gradient_state_valid && self.q_matches_cache(q) {
            return true;
        }

        if self.rev_factor.is_some() {
            if !self.q_matches_cache(q) {
                self.invalidate_q_cache();
                self.cached_q = Some(q.to_vec());
            }
            self.ensure_atomic_c6_derivatives_allocated(nat);
            self.rev_factor.as_ref().unwrap().atomic_c6_into(
                q,
                self.cached_c6.as_mut().unwrap(),
                Some((
                    self.cached_dc6dcn.as_mut().unwrap(),
                    self.cached_dc6dq.as_mut().unwrap(),
                )),
            );
            self.cached_gradient_state_valid = true;
            return false;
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

        model.fill_atomic_c6(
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
    fn cached_state(&self) -> (&Array2<Real>, &Array2<Real>, &Array2<Real>) {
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

pub use crate::d4::Model as D4DispersionModel;

pub use crate::d4::damping::ScreenedDampingParameters;

/// Container for self-consistent D4 dispersion interactions
///
/// Reference: tblite/disp/d4.f90::d4_dispersion
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AtmGradientMultiplicity {
    /// Preserve `dftd4/damping/atm.f90`, which omits `triple_scale` only from
    /// the primitive-cell Cartesian gradient.
    UnitCartesianWeight,
    /// Differentiate the SI Eq. 161 energy with the same unordered-triple
    /// multiplicity used by its energy, CN adjoint, and lattice derivative.
    Variational,
}

#[derive(Debug)]
pub struct D4Dispersion {
    model: D4DispersionModel,
    damping: RationalDampingParameters,
    screened_pair: Option<ScreenedDampingParameters>,
    atm_gradient_multiplicity: AtmGradientMultiplicity,
    cutoff: RealspaceCutoff,
    cutoff_widths: [Real; 2],
}

impl D4Dispersion {
    /// Set pair and ATM switching widths in Bohr for standard D4 or g-xTB revD4.
    /// This explicit numerical truncation policy does not change either default.
    /// Zero preserves the hard cutoff. Widths above the radius cover the full interval.
    pub fn with_cutoff_widths(mut self, widths: [Real; 2]) -> Result<Self> {
        if widths
            .iter()
            .any(|width| !width.is_finite() || *width < 0.0)
        {
            return Err(Error::InvalidInput(
                "D4 cutoff widths must be finite and nonnegative".into(),
            ));
        }
        if widths != [0.0; 2] && matches!(self.model, D4DispersionModel::D4S(_)) {
            return Err(Error::InvalidInput(
                "smooth real-space cutoffs support standard D4 and D4S-rev; D4S is unsupported"
                    .into(),
            ));
        }
        self.cutoff_widths = widths;
        Ok(self)
    }

    /// Set positive, finite real-space radii in Bohr.
    pub fn with_cutoff(mut self, cutoff: RealspaceCutoff) -> Result<Self> {
        if [cutoff.disp2, cutoff.disp3, cutoff.cn]
            .iter()
            .any(|radius| !radius.is_finite() || *radius <= 0.0)
        {
            return Err(Error::InvalidInput(
                "D4 cutoff radii must be finite and positive".into(),
            ));
        }
        self.cutoff = cutoff;
        Ok(self)
    }

    /// Differentiate periodic ATM energies with their unordered-triple weights.
    /// The retained released-source route omits these weights in Cartesian forces.
    pub fn with_variational_atm_derivatives(mut self) -> Self {
        self.atm_gradient_multiplicity = AtmGradientMultiplicity::Variational;
        self
    }

    fn from_parts(
        model: D4DispersionModel,
        damping: RationalDampingParameters,
        screened_pair: Option<ScreenedDampingParameters>,
        atm_gradient_multiplicity: AtmGradientMultiplicity,
        cutoff: RealspaceCutoff,
    ) -> Self {
        Self {
            model,
            damping,
            screened_pair,
            atm_gradient_multiplicity,
            cutoff,
            cutoff_widths: [0.0; 2],
        }
    }

    /// Construct a standard self-consistent D4 model with explicit damping and charge scaling.
    pub fn standard(
        structure: &Structure,
        damping: RationalDampingParameters,
        charge_model: D4QMod,
    ) -> Self {
        Self::from_standard_model(D4Model::new(structure, charge_model), damping)
    }

    /// Construct a standard D4 dispersion engine from an already-configured [`D4Model`]
    /// (for example with custom `(ga, gc, wf)` such as `r2SCAN-3c`).
    pub fn from_standard_model(model: D4Model, damping: RationalDampingParameters) -> Self {
        Self::from_parts(
            D4DispersionModel::D4(model),
            damping,
            None,
            AtmGradientMultiplicity::UnitCartesianWeight,
            RealspaceCutoff {
                cn: 30.0,
                disp2: 50.0,
                disp3: 25.0,
            },
        )
    }

    /// Construct a smooth self-consistent D4S model with explicit damping and charge scaling.
    pub fn smooth(
        structure: &Structure,
        damping: RationalDampingParameters,
        charge_model: D4QMod,
    ) -> Self {
        Self::from_parts(
            D4DispersionModel::D4S(D4SModel::new(structure, charge_model)),
            damping,
            None,
            AtmGradientMultiplicity::UnitCartesianWeight,
            RealspaceCutoff {
                cn: 30.0,
                disp2: 50.0,
                disp3: 25.0,
            },
        )
    }

    /// Construct an equation-level self-consistent D4S-rev model.
    pub fn revised_smooth(structure: &Structure, damping: RationalDampingParameters) -> Self {
        Self::from_parts(
            D4DispersionModel::D4SRev(RevD4Model::new(structure)),
            damping,
            None,
            AtmGradientMultiplicity::Variational,
            RealspaceCutoff {
                cn: 30.0,
                disp2: 50.0,
                disp3: 25.0,
            },
        )
    }

    /// Construct the GFN2-xTB self-consistent D4 model.
    pub fn from_gfn2(structure: &Structure) -> Self {
        Self::standard(structure, GFN2_D4_DAMPING, D4QMod::Gfn2)
    }

    /// Construct the sole production g-xTB D4S-rev model.
    ///
    /// The current-release scalar parameters are combined with the variational periodic ATM
    /// derivative, so energy, coordination-number response, Cartesian gradient and lattice
    /// derivative share one physical contract.
    pub fn from_gxtb(structure: &Structure) -> Self {
        Self::from_parts(
            D4DispersionModel::D4SRev(RevD4Model::new(structure)),
            Self::gxtb_current_damping(),
            Some(Self::gxtb_current_screened_pair()),
            AtmGradientMultiplicity::Variational,
            Self::gxtb_current_cutoff(),
        )
    }

    fn gxtb_current_damping() -> RationalDampingParameters {
        RationalDampingParameters {
            s6: GXTB_D4_S6,
            s8: GXTB_D4_S8,
            s9: GXTB_D4_S9,
            a1: GXTB_D4_A1,
            a2: GXTB_D4_A2,
            alp: GXTB_D4_ALP,
        }
    }

    fn gxtb_current_screened_pair() -> ScreenedDampingParameters {
        ScreenedDampingParameters {
            s6: GXTB_D4_S6,
            s8: GXTB_D4_S8,
            s9: GXTB_D4_S9,
            a1: GXTB_D4_A1,
            a2: GXTB_D4_A2,
            beta: GXTB_D4_SCREENING_BETA,
            rs: GXTB_D4_SCREENING_RS,
            alp: GXTB_D4_ALP,
        }
    }

    pub const fn gxtb_current_cutoff() -> RealspaceCutoff {
        RealspaceCutoff {
            cn: GXTB_D4_CUTOFF_CN,
            disp2: GXTB_D4_CUTOFF_DISP2,
            disp3: GXTB_D4_CUTOFF_DISP3,
        }
    }

    /// Historical executable behavior retained only for explicitly enabled audit comparisons.
    #[doc(hidden)]
    pub fn from_inactive_released_binary_audit(structure: &Structure) -> Self {
        Self::from_parts(
            D4DispersionModel::D4SRev(RevD4Model::new(structure)),
            Self::gxtb_current_damping(),
            Some(Self::gxtb_current_screened_pair()),
            AtmGradientMultiplicity::UnitCartesianWeight,
            Self::gxtb_current_cutoff(),
        )
    }

    /// Return the selected D4-family model.
    #[inline]
    pub const fn model(&self) -> &D4DispersionModel {
        &self.model
    }

    /// Return the standard D4 model when that family is selected.
    #[inline]
    pub fn standard_model(&self) -> Option<&D4Model> {
        self.model.as_standard()
    }

    /// Return the rational damping parameters.
    #[inline]
    pub const fn damping(&self) -> RationalDampingParameters {
        self.damping
    }

    pub fn lattice_kernel_parameters(&self) -> ([[f32; 4]; 2], [f32; 2], f32) {
        Self::kernel_parameters(self.damping, self.screened_pair.as_ref(), self.cutoff_widths)
    }

    /// Return the resident damping parameters without allocating a CPU model.
    pub fn gxtb_kernel_parameters(widths: [Real; 2]) -> ([[f32; 4]; 2], [f32; 2], f32) {
        Self::kernel_parameters(Self::gxtb_current_damping(), Some(&Self::gxtb_current_screened_pair()), widths)
    }

    fn kernel_parameters(
        damping: RationalDampingParameters,
        screened: Option<&ScreenedDampingParameters>,
        widths: [Real; 2],
    ) -> ([[f32; 4]; 2], [f32; 2], f32) {
        let pair = [damping.s6, damping.s8, damping.a1, damping.a2];
        let atm = [screened.map_or(0.0, |p| p.beta), screened.map_or(0.0, |p| p.rs), damping.s9, damping.alp];
        ([pair.map(|x| x as f32), atm.map(|x| x as f32)], widths.map(|x| x as f32), u32::from(screened.is_some()) as f32)
    }

    /// Return the real-space cutoffs.
    #[inline]
    pub const fn cutoff(&self) -> RealspaceCutoff {
        self.cutoff
    }

    //========================================================================
    // Core Methods (Direct Fortran Translation)
    //========================================================================



    /// Compute D4 non-self-consistent contribution (Fortran get_engrad analogue).
    ///
    /// Reference: tblite/disp/d4.f90::get_dispersion_nonsc
    /// and dftd4/damping/atm.f90::get_atm_dispersion_energy
    fn compute_non_scf_energy(
        &self,
        structure: &Structure,
        d4_cache: &DispersionCache,
    ) -> Result<Real> {
        Ok(self.compute_non_scf_energies(structure, d4_cache)?.sum())
    }

    #[inline]
    fn atm_damping(&self) -> atm::AtmDamping<'_> {
        if let Some(screened) = self.screened_pair.as_ref() {
            atm::AtmDamping::Screened(screened)
        } else {
            atm::AtmDamping::Rational(&self.damping)
        }
    }

    #[inline]
    fn cn_en_table(&self) -> Option<&[Real]> {
        if matches!(self.model, D4DispersionModel::D4SRev(_)) {
            None
        } else {
            Some(self.model.en())
        }
    }

    fn build_pair_cache(
        &self,
        structure: &Structure,
        element_indices: &[usize],
        trans: &Array2<Real>,
        with_grad: bool,
        need_sym_adj: bool,
    ) -> PairCache {
        if let Some(screened) = self.screened_pair.as_ref() {
            PairCache::build_screened(
                structure,
                self.model.r4r2(),
                element_indices,
                screened,
                trans,
                self.cutoff.disp2,
                self.cutoff_widths[0],
                with_grad,
                need_sym_adj,
            )
        } else {
            PairCache::build_rational(
                structure,
                self.model.r4r2(),
                element_indices,
                &self.damping,
                trans,
                self.cutoff.disp2,
                self.cutoff_widths[0],
                with_grad,
                need_sym_adj,
            )
        }
    }

    /// Accumulate coordination-number chain rule on the fly without `(3, N, N)`
    /// `dcndr` or `(3, 3, N)` `dcnd_l` allocations.
    fn accumulate_cn_chain_rule(
        &self,
        structure: &Structure,
        d4_cache: &DispersionCache,
        dedcn: &[Real],
        gradient: &mut Array2<Real>,
        sigma: Option<&mut Array2<Real>>,
    ) -> Result<()> {
        let nat = structure.natoms;
        if nat == 0 {
            return Ok(());
        }
        let pos_owned;
        let positions: &[[Real; 3]] = if d4_cache.positions.len() == nat {
            &d4_cache.positions
        } else {
            pos_owned = structure
                .positions
                .iter()
                .map(|p| [p.x, p.y, p.z])
                .collect::<Vec<_>>();
            &pos_owned
        };
        let elem_owned;
        let element_indices: &[usize] = if d4_cache.element_indices.len() == nat {
            &d4_cache.element_indices
        } else {
            elem_owned = self.model.element_indices(structure);
            &elem_owned
        };
        let trans_owned;
        let cn_trans: &[[Real; 3]] = if !d4_cache.cn_lattice_points.is_empty() {
            &d4_cache.cn_lattice_points
        } else {
            let (periodic, lat_arr) = dispersion_lattice(structure);
            let lattr =
                mctc::lattice::get_lattice_points_cutoff(&periodic, lat_arr.view(), self.cutoff.cn)?;
            trans_owned = (0..lattr.ncols())
                .map(|tr| [lattr[[0, tr]], lattr[[1, tr]], lattr[[2, tr]]])
                .collect::<Vec<_>>();
            &trans_owned
        };
        crate::d4::ncoord::accumulate_cn_gradient_sigma(
            positions,
            element_indices,
            cn_trans,
            self.cutoff.cn,
            self.model.rcov(),
            self.cn_en_table(),
            dedcn,
            gradient,
            sigma,
        );
        Ok(())
    }

    /// Compute atom-resolved D4 non-self-consistent contribution.
    fn compute_non_scf_energies(
        &self,
        structure: &Structure,
        d4_cache: &DispersionCache,
    ) -> Result<Array1<Real>> {
        #[cfg(test)]
        D4_NONSC_ATOMWISE_ENERGY_CALLS.with(|calls| calls.set(calls.get() + 1));

        let nat = structure.natoms;
        if nat == 0
            || (nat < 2 && structure.periodic == mctc::io::PeriodicBoundary::None)
            || self.damping.s9.abs() < f64::EPSILON
        {
            return Ok(Array1::zeros(nat));
        }

        let elem_owned;
        let element_indices: &[usize] = if d4_cache.element_indices.len() == nat {
            &d4_cache.element_indices
        } else {
            elem_owned = self.model.element_indices(structure);
            &elem_owned
        };

        let (periodic, lat_arr) = dispersion_lattice(structure);
        let trans =
            mctc::lattice::get_lattice_points_cutoff(&periodic, lat_arr.view(), self.cutoff.disp3)?;
        let atm_damping = self.atm_damping();
        let debug_nonsc = env_flag_set("TB_DEBUG_D4_NONSC");

        let q0 = vec![0.0; nat];
        let energies = if let D4DispersionModel::D4(standard) = &self.model {
            let mref = standard.max_reference_count();
            let mut gw0 = vec![0.0; nat * mref];
            standard.weight_references_flat(
                element_indices,
                &d4_cache.cn,
                &q0,
                &mut gw0,
                None,
                None,
            );
            let energies = atm::atm_energies(
                structure,
                element_indices,
                standard.r4r2(),
                &trans,
                self.cutoff.disp3,
                self.cutoff_widths[1],
                atm_damping,
                atm::AtmC6Source::FlatWeights {
                    model: standard,
                    element_indices,
                    mref,
                    gw: &gw0,
                    dgwdcn: None,
                },
            );
            if debug_nonsc {
                let cn_norm = slice_norm(&d4_cache.cn);
                let mut c6_sum2 = 0.0;
                let mut c6_max = 0.0_f64;
                for i in 0..nat {
                    let zi = element_indices[i];
                    let wi = &gw0[i * mref..(i + 1) * mref];
                    for j in 0..nat {
                        let zj = element_indices[j];
                        let wj = &gw0[j * mref..(j + 1) * mref];
                        let v = standard.pair_c6_flat(zi, zj, wi, wj);
                        c6_sum2 += v * v;
                        c6_max = c6_max.max(v.abs());
                    }
                }
                eprintln!(
                    "DBG_D4_NONSC cn_norm={:.12} c6_norm={:.12} c6_max={:.12} ntrans={} energy={:.12}",
                    cn_norm,
                    c6_sum2.sqrt(),
                    c6_max,
                    trans.ncols(),
                    energies.sum()
                );
            }
            energies
        } else if let Some(factors) = d4_cache.rev_factor.as_ref().filter(|_| !debug_nonsc) {
            let (charge_scales, _) = factors.charge_values(&q0);
            atm::atm_energies(
                structure,
                element_indices,
                self.model.r4r2(),
                &trans,
                self.cutoff.disp3,
                self.cutoff_widths[1],
                atm_damping,
                atm::AtmC6Source::RevFactors {
                    factors,
                    charge_scales: &charge_scales,
                },
            )
        } else {
            let mut c6 = Array2::zeros((nat, nat));
            if let Some(factors) = d4_cache.rev_factor.as_ref() {
                factors.atomic_c6_into(&q0, &mut c6, None);
            } else {
                let model = &self.model;
                let mut gwvec = Array3::zeros((model.max_reference_count(), nat, model.ncoup()));
                model.fill_reference_weights(structure, &d4_cache.cn, &q0, &mut gwvec, None, None);
                model.fill_atomic_c6(structure, &gwvec, None, None, &mut c6, None, None);
            }
            let energies = atm::atm_energies(
                structure,
                element_indices,
                self.model.r4r2(),
                &trans,
                self.cutoff.disp3,
                self.cutoff_widths[1],
                atm_damping,
                atm::AtmC6Source::Dense {
                    c6: &c6,
                    dc6dcn: None,
                },
            );
            if debug_nonsc {
                let cn_norm = slice_norm(&d4_cache.cn);
                let c6_norm = array2_norm(&c6);
                let c6_max = c6.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
                eprintln!(
                    "DBG_D4_NONSC cn_norm={:.12} c6_norm={:.12} c6_max={:.12} ntrans={} energy={:.12}",
                    cn_norm,
                    c6_norm,
                    c6_max,
                    trans.ncols(),
                    energies.sum()
                );
            }
            energies
        };

        Ok(energies)
    }

    /// Compute the non-self-consistent ATM contribution together with
    /// its gradient, stress, and CN chain-rule term.
    ///
    /// Reference:
    /// - tblite/src/tblite/disp/d4.f90::get_dispersion_nonsc
    /// - tblite/subprojects/dftd4/src/dftd4/damping/atm.f90::get_atm_dispersion_derivs
    fn compute_non_scf_gradient_sigma(
        &self,
        structure: &Structure,
        d4_cache: &DispersionCache,
    ) -> Result<(Real, Array2<Real>, Array2<Real>)> {
        let (energy, _energies, pair_gradient, pair_sigma, cn_gradient, cn_sigma, _) =
            self.compute_non_scf_gradient_sigma_components(structure, d4_cache, false)?;
        let gradient = pair_gradient + cn_gradient;
        let sigma = pair_sigma + cn_sigma;
        Ok((energy, gradient, sigma))
    }

    fn compute_non_scf_gradient_sigma_atomwise(
        &self,
        structure: &Structure,
        d4_cache: &DispersionCache,
    ) -> Result<(Real, Array1<Real>, Array2<Real>, Array2<Real>)> {
        let nat = structure.natoms;
        let (energy, energies, pair_gradient, pair_sigma, cn_gradient, cn_sigma, _) =
            self.compute_non_scf_gradient_sigma_components(structure, d4_cache, true)?;
        let gradient = pair_gradient + cn_gradient;
        let sigma = pair_sigma + cn_sigma;
        Ok((
            energy,
            energies.unwrap_or_else(|| Array1::zeros(nat)),
            gradient,
            sigma,
        ))
    }

    fn compute_non_scf_gradient_sigma_components(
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
        #[cfg(test)]
        D4_NONSC_DERIVATIVE_CALLS.with(|calls| calls.set(calls.get() + 1));

        let nat = structure.natoms;
        let energies = collect_atomwise.then(|| Array1::zeros(nat));
        let pair_gradient = Array2::zeros((nat, 3));
        let pair_sigma = Array2::zeros((3, 3));
        let mut cn_gradient = Array2::zeros((nat, 3));
        let mut cn_sigma = Array2::zeros((3, 3));

        if nat == 0
            || (nat < 2 && structure.periodic == mctc::io::PeriodicBoundary::None)
            || self.damping.s9.abs() < f64::EPSILON
        {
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

        let elem_owned;
        let element_indices: &[usize] = if d4_cache.element_indices.len() == nat {
            &d4_cache.element_indices
        } else {
            elem_owned = self.model.element_indices(structure);
            &elem_owned
        };

        let (periodic, lat_arr) = dispersion_lattice(structure);
        let trans =
            mctc::lattice::get_lattice_points_cutoff(&periodic, lat_arr.view(), self.cutoff.disp3)?;
        let atm_damping = self.atm_damping();
        let variational = matches!(
            self.atm_gradient_multiplicity,
            AtmGradientMultiplicity::Variational
        );
        let q0 = vec![0.0; nat];

        let out = if let D4DispersionModel::D4(standard) = &self.model {
            let mref = standard.max_reference_count();
            let mut gw0 = vec![0.0; nat * mref];
            let mut dgwdcn0 = vec![0.0; nat * mref];
            standard.weight_references_flat(
                element_indices,
                &d4_cache.cn,
                &q0,
                &mut gw0,
                Some(&mut dgwdcn0),
                None,
            );
            atm::atm_derivatives(
                structure,
                element_indices,
                standard.r4r2(),
                &trans,
                self.cutoff.disp3,
                self.cutoff_widths[1],
                atm_damping,
                atm::AtmC6Source::FlatWeights {
                    model: standard,
                    element_indices,
                    mref,
                    gw: &gw0,
                    dgwdcn: Some(&dgwdcn0),
                },
                variational,
                collect_atomwise,
                true,
            )
        } else if let Some(factors) = d4_cache.rev_factor.as_ref() {
            let (charge_scales, _) = factors.charge_values(&q0);
            atm::atm_derivatives(
                structure,
                element_indices,
                self.model.r4r2(),
                &trans,
                self.cutoff.disp3,
                self.cutoff_widths[1],
                atm_damping,
                atm::AtmC6Source::RevFactors {
                    factors,
                    charge_scales: &charge_scales,
                },
                variational,
                collect_atomwise,
                true,
            )
        } else {
            let mut c6 = Array2::zeros((nat, nat));
            let mut dc6dcn = Array2::zeros((nat, nat));
            let model = &self.model;
            let shape = (model.max_reference_count(), nat, model.ncoup());
            let mut gwvec = Array3::zeros(shape);
            let mut gwdcn = Array3::zeros(shape);
            let mut gwdq = Array3::zeros(shape);
            let mut dc6dq_scratch = Array2::zeros((nat, nat));
            model.fill_reference_weights(
                structure,
                &d4_cache.cn,
                &q0,
                &mut gwvec,
                Some(&mut gwdcn),
                Some(&mut gwdq),
            );
            model.fill_atomic_c6(
                structure,
                &gwvec,
                Some(&gwdcn),
                Some(&gwdq),
                &mut c6,
                Some(&mut dc6dcn),
                Some(&mut dc6dq_scratch),
            );
            atm::atm_derivatives(
                structure,
                element_indices,
                self.model.r4r2(),
                &trans,
                self.cutoff.disp3,
                self.cutoff_widths[1],
                atm_damping,
                atm::AtmC6Source::Dense {
                    c6: &c6,
                    dc6dcn: Some(&dc6dcn),
                },
                variational,
                collect_atomwise,
                true,
            )
        };

        self.accumulate_cn_chain_rule(
            structure,
            d4_cache,
            out.dedcn.as_slice().expect("contiguous ATM dedcn"),
            &mut cn_gradient,
            Some(&mut cn_sigma),
        )?;

        Ok((
            out.energy,
            out.energies,
            out.gradient,
            out.sigma,
            cn_gradient,
            cn_sigma,
            out.dedcn,
        ))
    }

    /// Update dispersion cache
    ///
    /// Reference: tblite/disp/d4.f90::update
    pub fn update(&self, structure: &Structure, d4_cache: &mut DispersionCache) -> Result<()> {
        self.update_for_request(structure, d4_cache, true)
    }

    pub fn update_for_request(
        &self,
        structure: &Structure,
        d4_cache: &mut DispersionCache,
        derivatives: bool,
    ) -> Result<()> {
        let collect_timing = env_flag_set("TB_DEBUG_D4_UPDATE_TIMING");
        #[cfg(not(target_arch = "wasm32"))]
        let total_started = collect_timing.then(std::time::Instant::now);
        #[cfg(not(target_arch = "wasm32"))]
        let stage_started = collect_timing.then(std::time::Instant::now);
        let nat = structure.natoms;
        let model = &self.model;
        let mref = model.max_reference_count();
        let ncoup = model.ncoup();
        if d4_cache.cn.len() != nat {
            *d4_cache = DispersionCache::new(0);
        }

        // Invalidate the geometry owner before rebuilding, including error paths.
        // This also avoids retaining two generations of the quadratic factors.
        d4_cache.rev_factor = None;
        d4_cache.pair_cache = None;
        d4_cache.invalidate_q_cache();
        d4_cache.debug_potential_calls = 0;
        let is_standard = matches!(self.model, D4DispersionModel::D4(_));
        if is_standard {
            d4_cache.ensure_allocated(mref, nat, 1);
        } else if !matches!(self.model, D4DispersionModel::D4SRev(_)) {
            let dense_shape_changed = d4_cache
                .dispmat
                .as_ref()
                .map(|a| a.shape() != [mref, nat, mref, nat])
                .unwrap_or(true);
            if dense_shape_changed {
                d4_cache.dispmat = Some(Array4::zeros((mref, nat, mref, nat)));
                d4_cache.cached_full_vvec_valid = false;
                d4_cache.element_indices.clear();
                d4_cache.species_atoms.clear();
                d4_cache.active_dispersion_partners.clear();
            }
            d4_cache.disp_contract_flat.clear();
            d4_cache.gw_flat.clear();
            d4_cache.dgwdcn_flat.clear();
            d4_cache.dgwdq_flat.clear();
            d4_cache.vvec = None;
            if d4_cache
                .gwvec
                .as_ref()
                .map(|a| a.shape() != [mref, nat, ncoup])
                .unwrap_or(true)
            {
                d4_cache.gwvec = Some(Array3::zeros((mref, nat, ncoup)));
                d4_cache.cached_full_vvec_valid = false;
            }
            d4_cache.last_ncoup = ncoup;
        }

        let (periodic, lat_arr) = dispersion_lattice(structure);
        let element_indices = model.element_indices(structure);
        let species_atoms = species_atoms_for_indices(&element_indices, model.unique_vec().len());
        let positions: Vec<[Real; 3]> = structure
            .positions
            .iter()
            .map(|p| [p.x, p.y, p.z])
            .collect();

        // Get lattice points for CN calculation and compute CN on the fly
        // without allocating (3, N, N) dcndr or (3, 3, N) dcnd_l.
        let lattr =
            mctc::lattice::get_lattice_points_cutoff(&periodic, lat_arr.view(), self.cutoff.cn)?;
        let cn_trans: Vec<[Real; 3]> = (0..lattr.ncols())
            .map(|tr| [lattr[[0, tr]], lattr[[1, tr]], lattr[[2, tr]]])
            .collect();
        d4_cache.cn.resize(nat, 0.0);
        crate::d4::ncoord::compute_cn_fast(
            &positions,
            &element_indices,
            &cn_trans,
            self.cutoff.cn,
            model.rcov(),
            self.cn_en_table(),
            &mut d4_cache.cn,
        );
        d4_cache.dcndr = Array3::zeros((0, 0, 0));
        d4_cache.dcnd_l = Array3::zeros((0, 0, 0));
        d4_cache.positions = positions;
        d4_cache.cn_lattice_points = cn_trans;
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(started) = stage_started {
            eprintln!(
                "DBG_D4_UPDATE_BUCKET name=setup_and_cn total_ms={:.6}",
                1.0e3 * started.elapsed().as_secs_f64()
            );
        }

        #[cfg(not(target_arch = "wasm32"))]
        let stage_started = collect_timing.then(std::time::Instant::now);
        // Get lattice points for two-body dispersion
        let lattr_disp =
            mctc::lattice::get_lattice_points_cutoff(&periodic, lat_arr.view(), self.cutoff.disp2)?;
        d4_cache.disp_lattice_points = Some(lattr_disp.clone());

        // Calculate dispersion storage without expanding revised-D4 reference axes.
        if let D4DispersionModel::D4SRev(rev_model) = &self.model {
            let pair_cache =
                self.build_pair_cache(structure, &element_indices, &lattr_disp, derivatives, false);
            let factors = RevD4Factors::build_from_pair_cache(
                rev_model,
                &element_indices,
                &d4_cache.cn,
                &pair_cache,
            )?;
            d4_cache.pair_cache = Some(pair_cache);
            d4_cache.rev_factor = Some(factors);
            d4_cache.dispmat = None;
            d4_cache.disp_contract_flat.clear();
            d4_cache.gw_flat.clear();
            d4_cache.dgwdcn_flat.clear();
            d4_cache.dgwdq_flat.clear();
            d4_cache.gwvec = None;
            d4_cache.dgwdq = None;
            d4_cache.cached_gwdcn = None;
            d4_cache.vvec = None;
            d4_cache.active_dispersion_partners.clear();
            d4_cache.element_indices = element_indices;
            d4_cache.species_atoms = species_atoms;
            d4_cache.last_ncoup = ncoup;
        } else if is_standard {
            let pair_cache =
                self.build_pair_cache(structure, &element_indices, &lattr_disp, derivatives, true);
            d4_cache.pair_cache = Some(pair_cache);
            d4_cache.element_indices = element_indices;
            d4_cache.species_atoms = species_atoms;
        } else if let Some(ref mut dispmat) = d4_cache.dispmat {
            let pair_cache =
                self.build_pair_cache(structure, &element_indices, &lattr_disp, derivatives, false);
            d4_cache.pair_cache = Some(pair_cache);
            d4_cache.element_indices = element_indices;
            d4_cache.species_atoms = species_atoms;
            if let Some(screened) = self.screened_pair.as_ref() {
                fill_screened_dispersion_matrix(
                    structure,
                    model,
                    screened,
                    &lattr_disp,
                    self.cutoff.disp2,
                    dispmat,
                );
            } else {
                fill_dispersion_matrix(
                    structure,
                    model,
                    &self.damping,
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
                    'reference_pairs: for iref in 0..model.reference_count(izp).min(mref) {
                        for jref in 0..model.reference_count(jzp).min(mref) {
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
            if env_flag_set("TB_DEBUG_D4_ACTIVE_PAIRS") {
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
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(started) = stage_started {
            eprintln!(
                "DBG_D4_UPDATE_BUCKET name=dispersion_storage total_ms={:.6}",
                1.0e3 * started.elapsed().as_secs_f64()
            );
        }
        #[cfg(not(target_arch = "wasm32"))]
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
    fn coordination_numbers_for_request(
        &self,
        structure: &Structure,
        trans: &ndarray::Array2<Real>,
        derivatives: bool,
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
        let model = &self.model;
        for (idx, &z) in model.unique_vec().iter().enumerate() {
            let zi = z as usize;
            if zi <= max_atomic_number {
                rcov[zi] = model.rcov()[idx];
                en[zi] = model.en()[idx];
            }
        }

        let mut cn = ndarray::Array1::zeros(nat);
        let extent = if derivatives { nat } else { 0 };
        let mut dcndr = ndarray::Array3::zeros((3, extent, extent));
        let mut dcnd_l = ndarray::Array3::zeros((3, 3, extent));

        if matches!(self.model, D4DispersionModel::D4SRev(_)) {
            // Released new_d4srev_dispersion calls mctc_ncoord::new_ncoord
            // with cn_count%erf=3 and no electronegativity array.
            crate::d4::ncoord::get_coordination_number_erf(
                nat,
                &at,
                &xyz,
                trans,
                self.cutoff.cn,
                &rcov,
                &mut cn,
                derivatives.then_some(&mut dcndr),
                derivatives.then_some(&mut dcnd_l),
            );
        } else {
            crate::d4::ncoord::get_coordination_number(
                nat,
                &at,
                &xyz,
                trans,
                self.cutoff.cn,
                &rcov,
                &en,
                &mut cn,
                derivatives.then_some(&mut dcndr),
                derivatives.then_some(&mut dcnd_l),
            );
        }

        Ok((cn.to_vec(), dcndr, dcnd_l))
    }

    #[cfg(test)]
    fn max_reference_count(&self) -> usize {
        self.model.max_reference_count()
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
        d4_cache: &mut DispersionCache,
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

        self.update(structure, d4_cache)?;
        let model = &self.model;
        let mref = model.max_reference_count();
        let ncoup = model.ncoup();

        let mut gwvec = Array3::zeros((mref, nat, ncoup));
        let mut gwdcn = Array3::zeros((mref, nat, ncoup));
        let mut dgwdq = Array3::zeros((mref, nat, ncoup));
        model.fill_reference_weights(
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
        model.fill_atomic_c6(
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

        if let Some(factors) = d4_cache.rev_factor.as_ref() {
            let (energies, potential) = factors.energy_potential(q.as_slice().unwrap());
            two_body_energy = energies.sum();
            atom_potential = potential;
        } else if ncoup == 1 {
            let element_indices = model.element_indices(structure);
            let species_atoms = species_atoms_for_indices(&element_indices, model.unique_vec().len());
            let mut vvec = Array2::zeros((mref, nat));
            if let Some(pairs) = d4_cache.pair_cache.as_ref().filter(|p| p.has_symmetric_adjacency()) {
                let gw_flat = array2_to_flat(gwvec.index_axis(Axis(2), 0), mref, nat);
                let mut scratch = vec![0.0; nat * mref];
                let mut v_flat = vec![0.0; nat * mref];
                pairs.apply_factorized_flat(
                    model,
                    &element_indices,
                    &species_atoms,
                    &gw_flat,
                    1.0,
                    &mut scratch,
                    &mut v_flat,
                    mref,
                );
                vvec = flat_to_array2(&v_flat, mref, nat);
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
            let element_indices = d4_cache.element_indices_for(nat)?;

            for iat in 0..nat {
                let izp = element_indices[iat];
                for jat in 0..nat {
                    let jzp = element_indices[jat];
                    for iref in 0..model.reference_count(izp).min(mref) {
                        for jref in 0..model.reference_count(jzp).min(mref) {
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

        let atm_atomwise_energy = self.compute_non_scf_energies(structure, d4_cache)?;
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
    pub fn prepare_d4srev_resident_f32(
        &self,
        structure: &Structure,
        d4_cache: &mut DispersionCache,
    ) -> Result<GxtbD4SRevResidentF32> {
        let model = match &self.model {
            D4DispersionModel::D4SRev(model) => model,
            _ => {
                return Err(Error::InvalidInput(
                    "resident g-xTB dispersion requires the D4S-rev model".to_string(),
                ));
            }
        };
        let nat = structure.natoms;
        if nat == 0 || model.ncoup != nat {
            return Err(Error::InvalidInput(format!(
                "resident D4S-rev requires one coupling per atom, got nat={nat} ncoup={}",
                model.ncoup
            )));
        }
        // The update allocates dense Real matrices. The resident shader indexes pairs with u32.
        nat.checked_mul(nat)
            .filter(|&pairs| u32::try_from(pairs).is_ok())
            .and_then(|pairs| std::alloc::Layout::array::<Real>(pairs).ok())
            .ok_or_else(|| Error::InvalidInput("resident D4S-rev pair extent overflow".into()))?;
        self.update(structure, d4_cache)?;
        let factors = d4_cache.rev_factor.as_ref().ok_or_else(|| {
            Error::InvalidInput("resident D4S-rev pair factors are unavailable".into())
        })?;
        let element_indices = model.element_indices(structure);
        let charge_parameters: Vec<_> = factors
            .parameters
            .iter()
            .map(|p| p.map(|value| value as f32))
            .collect();
        let kernel_matrix: Vec<f32> = factors.dense_kernel_f32();
        if charge_parameters
            .iter()
            .flatten()
            .chain(kernel_matrix.iter())
            .any(|x| !x.is_finite())
        {
            return Err(Error::InvalidInput(
                "resident D4S-rev factors exceed finite f32 range".into(),
            ));
        }
        let mut atm_c6 = Array2::zeros((nat, nat));
        factors.atomic_c6_into(&vec![0.0; nat], &mut atm_c6, None);
        let atm_atoms = structure
            .positions
            .iter()
            .zip(&element_indices)
            .map(|(position, &species)| {
                [
                    position.x as f32,
                    position.y as f32,
                    position.z as f32,
                    self.model.r4r2()[species] as f32,
                ]
            })
            .collect();
        let mut atm_damping = [
            (self.cutoff.disp3 * self.cutoff.disp3) as f32,
            self.damping.s9 as f32,
            self.damping.a1 as f32,
            self.damping.a2 as f32,
        ];
        let mut atm_screening = [0.0, 0.0, (self.damping.alp / 3.0) as f32, 0.0];
        if let Some(screened) = self.screened_pair.as_ref() {
            atm_damping[1..].copy_from_slice(&[
                screened.s9 as f32,
                screened.a1 as f32,
                screened.a2 as f32,
            ]);
            atm_screening = [screened.beta as f32, screened.rs as f32, 0.0, 1.0];
        }
        if self.damping.s9.abs() < f64::EPSILON {
            atm_damping[1] = 0.0;
        }
        let periodic_atm = if structure.periodic != mctc::io::PeriodicBoundary::None {
            Some(self.compute_non_scf_energies(structure, d4_cache)?.to_vec())
        } else {
            None
        };

        // Keep only immutable model tables and integer species ownership for the
        // direct response graph. Geometry derivatives and expanded response
        // coefficients remain device-owned.
        let packed = self.model.pack_reference_data()
            .map_err(|message| Error::InvalidInput(message.into()))?;
        let direct_species = packed.species;
        let direct_species_charge = packed.charge;
        let direct_references = packed.references;
        let direct_wf = packed.wf;
        let direct_reference_c6 = packed.c6;
        Ok(GxtbD4SRevResidentF32 {
            periodic_atm,
            kernel_matrix,
            charge_parameters,
            direct_atom_species: element_indices.iter().map(|&value| value as u32).collect(),
            direct_coordination_numbers: d4_cache.cn.iter().map(|&value| value as f32).collect(),
            direct_atom_r4r2: element_indices.iter().map(|&value| model.r4r2()[value] as f32).collect(),
            direct_species,
            direct_species_charge,
            direct_references,
            direct_wf,
            direct_reference_c6,
            direct_max_reference_count: u32::try_from(model.max_reference_count()).map_err(|_| {
                Error::InvalidInput("D4 direct maximum reference count exceeds u32".into())
            })?,
            direct_pair_damping: [
                self.damping.s6 as f32,
                self.damping.s8 as f32,
                self.damping.a1 as f32,
                self.damping.a2 as f32,
            ],
            direct_atm_damping: [
                self.screened_pair.as_ref().map_or(0.0, |p| p.beta) as f32,
                self.screened_pair.as_ref().map_or(0.0, |p| p.rs) as f32,
                self.damping.s9 as f32,
                self.damping.alp as f32,
            ],
            direct_cutoffs: [
                self.cutoff.disp2 as f32,
                self.cutoff.disp3 as f32,
                self.cutoff_widths[0].min(self.cutoff.disp2) as f32,
                self.cutoff_widths[1].min(self.cutoff.disp3) as f32,
            ],
            atm_c6: atm_c6.iter().map(|&value| value as f32).collect(),
            atm_atoms,
            atm_damping,
            atm_screening,
        })
    }

    /// Return the released erf-count D4S-rev coordination numbers.
    pub fn d4srev_coordination_numbers(&self, structure: &Structure) -> Result<Array1<Real>> {
        let mut cache = DispersionCache::new(0);
        self.update(structure, &mut cache)?;
        Ok(Array1::from_vec(cache.cn.clone()))
    }

    /// Evaluate only the D4S-rev two-body scalar for explicit charge and CN.
    ///
    /// Geometry controls the pair kernel; the caller-provided CN and charge
    /// control the reference weights. Each descriptor can vary independently.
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
        let mut cache = DispersionCache::new(0);
        self.update(structure, &mut cache)?;
        let d4_cache = &mut cache;
        if matches!(self.model, D4DispersionModel::D4SRev(_)) {
            let factors = RevD4Factors::build(
                self,
                structure,
                coordination_numbers.as_slice().unwrap(),
                d4_cache
                    .disp_lattice_points
                    .as_ref()
                    .expect("prepared pair translations"),
            )?;
            return Ok(factors.energy_potential(q.as_slice().unwrap()).0.sum());
        }
        let model = &self.model;
        let mref = model.max_reference_count();
        let ncoup = model.ncoup();
        let mut weights = Array3::zeros((mref, nat, ncoup));
        model.fill_reference_weights(
            structure,
            coordination_numbers.as_slice().unwrap_or(&[]),
            q.as_slice().unwrap_or(&[]),
            &mut weights,
            None,
            None,
        );

        if ncoup == 1 {
            let element_indices = model.element_indices(structure);
            let species_atoms = species_atoms_for_indices(&element_indices, model.unique_vec().len());
            if let Some(pairs) = d4_cache.pair_cache.as_ref().filter(|p| p.has_symmetric_adjacency()) {
                let gw_flat = array2_to_flat(weights.index_axis(Axis(2), 0), mref, nat);
                let mut scratch = vec![0.0; nat * mref];
                let mut v_flat = vec![0.0; nat * mref];
                pairs.apply_factorized_flat(
                    model,
                    &element_indices,
                    &species_atoms,
                    &gw_flat,
                    1.0,
                    &mut scratch,
                    &mut v_flat,
                    mref,
                );
                return Ok(0.5
                    * v_flat
                        .iter()
                        .zip(gw_flat.iter())
                        .map(|(p, w)| p * w)
                        .sum::<Real>());
            } else if let Some(dispmat) = d4_cache.dispmat.as_ref() {
                let mut potential = Array2::zeros((mref, nat));
                apply_dispmat_fortran(
                    dispmat,
                    weights.index_axis(Axis(2), 0),
                    1.0,
                    potential.view_mut(),
                );
                return Ok(0.5
                    * potential
                        .iter()
                        .zip(weights.index_axis(Axis(2), 0).iter())
                        .map(|(potential, weight)| potential * weight)
                        .sum::<Real>());
            } else {
                return Err(Error::InvalidInput(
                    "D4S-rev two-body scalar is missing its pair kernel".to_string(),
                ));
            }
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
                for iref in 0..model.reference_count(izp).min(mref) {
                    for jref in 0..model.reference_count(jzp).min(mref) {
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
        let mut cache = DispersionCache::new(0);
        let source = self.d4srev_source_state_from_charge(structure, &mut cache, q)?;
        let debug = self.debug_state_from_charge(structure, &mut cache, q)?;
        let d4_cache = &mut cache;
        let (_, _, atm_pair_gradient, atm_pair_sigma, atm_cn_gradient, atm_cn_sigma, atm_dedcn) =
            self.compute_non_scf_gradient_sigma_components(structure, d4_cache, false)?;
        let atm_gradient = &atm_pair_gradient + &atm_cn_gradient;
        let atm_sigma = &atm_pair_sigma + &atm_cn_sigma;
        let (periodic, lat_arr) = dispersion_lattice(structure);
        let lattr_cn =
            mctc::lattice::get_lattice_points_cutoff(&periodic, lat_arr.view(), self.cutoff.cn)?;
        let (_cn, dcndr, dcnd_l) =
            self.coordination_numbers_for_request(structure, &lattr_cn, true)?;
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
            coordination_cartesian_derivatives: dcndr,
            coordination_lattice_derivatives: dcnd_l,
            atm_gradient,
            atm_sigma,
            two_body_energy: source.two_body_energy,
            atm_energy: source.atm_energy,
        })
    }

    pub fn debug_state_from_charge(
        &self,
        structure: &Structure,
        d4_cache: &mut DispersionCache,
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
        self.update(structure, d4_cache)?;
        let model = &self.model;
        let mref = model.max_reference_count();
        let ncoup = model.ncoup();

        let mut gwvec3 = Array3::zeros((mref, nat, ncoup));
        let mut gwdcn3 = Array3::zeros((mref, nat, ncoup));
        let mut dgwdq3 = Array3::zeros((mref, nat, ncoup));
        model.fill_reference_weights(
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
        model.fill_atomic_c6(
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
            let species_atoms = species_atoms_for_indices(&element_indices, model.unique_vec().len());
            if let Some(pairs) = d4_cache.pair_cache.as_ref().filter(|p| p.has_symmetric_adjacency()) {
                let gw_flat = array2_to_flat(gwvec3.index_axis(Axis(2), 0), mref, nat);
                let mut scratch = vec![0.0; nat * mref];
                let mut v_flat = vec![0.0; nat * mref];
                pairs.apply_factorized_flat(
                    model,
                    &element_indices,
                    &species_atoms,
                    &gw_flat,
                    1.0,
                    &mut scratch,
                    &mut v_flat,
                    mref,
                );
                vvec = flat_to_array2(&v_flat, mref, nat);
            } else if let Some(ref dispmat) = d4_cache.dispmat {
                apply_dispmat_fortran(dispmat, gwvec3.index_axis(Axis(2), 0), 1.0, vvec.view_mut());
            }
        }
        let gwvec = gwvec3.index_axis(Axis(2), 0).to_owned();
        let gwdcn = gwdcn3.index_axis(Axis(2), 0).to_owned();
        let dgwdq = dgwdq3.index_axis(Axis(2), 0).to_owned();
        let vvec_eff = &vvec * &dgwdq;
        let vat = vvec_eff.sum_axis(ndarray::Axis(0));

        let mut pair_gradient = Array2::zeros((nat, 3));
        let mut pair_sigma = Array2::zeros((3, 3));
        let mut dedcn = Array1::zeros(nat);
        self.accumulate_two_body_derivatives_dense(
            structure,
            d4_cache,
            &c6,
            &dc6dcn,
            &mut pair_gradient,
            Some(&mut pair_sigma),
            &mut dedcn,
        )?;
        let mut chain_gradient = Array2::zeros((nat, 3));
        let mut chain_sigma = Array2::zeros((3, 3));
        self.accumulate_cn_chain_rule(
            structure,
            d4_cache,
            dedcn.as_slice().expect("contiguous dedcn"),
            &mut chain_gradient,
            Some(&mut chain_sigma),
        )?;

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

    fn ensure_pair_cache_with_grad<'a>(
        &self,
        structure: &Structure,
        d4_cache: &'a mut DispersionCache,
    ) -> Result<&'a PairCache> {
        let need_rebuild = d4_cache
            .pair_cache
            .as_ref()
            .map(|p| p.nat != structure.natoms || !p.has_grad)
            .unwrap_or(true);
        if need_rebuild {
            let need_sym = d4_cache
                .pair_cache
                .as_ref()
                .map(|p| p.has_symmetric_adjacency())
                .unwrap_or_else(|| matches!(self.model, D4DispersionModel::D4(_)));
            let element_indices = if d4_cache.element_indices.len() == structure.natoms {
                d4_cache.element_indices.clone()
            } else {
                self.model.element_indices(structure)
            };
            let lattr_storage;
            let lattr = if let Some(cached) = d4_cache.disp_lattice_points.as_ref() {
                cached
            } else {
                let (periodic, lat_arr) = dispersion_lattice(structure);
                lattr_storage = mctc::lattice::get_lattice_points_cutoff(
                    &periodic,
                    lat_arr.view(),
                    self.cutoff.disp2,
                )?;
                &lattr_storage
            };
            d4_cache.pair_cache = Some(self.build_pair_cache(
                structure,
                &element_indices,
                lattr,
                true,
                need_sym,
            ));
        }
        Ok(d4_cache
            .pair_cache
            .as_ref()
            .expect("pair_cache was just ensured"))
    }

    fn accumulate_two_body_derivatives_dense(
        &self,
        structure: &Structure,
        d4_cache: &mut DispersionCache,
        c6: &Array2<Real>,
        dc6dcn: &Array2<Real>,
        gradient: &mut Array2<Real>,
        sigma: Option<&mut Array2<Real>>,
        dedcn: &mut Array1<Real>,
    ) -> Result<()> {
        let nat = structure.natoms;
        if nat == 0 || (nat < 2 && structure.periodic == mctc::io::PeriodicBoundary::None) {
            return Ok(());
        }
        let debug_pair_split = d4_pair_split_debug_enabled();
        let mut split = debug_pair_split.then(|| pair::PairSplitDebug::new(nat));
        let pairs = self.ensure_pair_cache_with_grad(structure, d4_cache)?;
        pairs.accumulate_derivatives_dense(c6, dc6dcn, gradient, sigma, dedcn, split.as_mut());
        if let Some(split) = split.as_ref() {
            debug_print_d4_gradient_if_requested(
                "pair_self",
                &Array2::zeros((nat, 3)),
                &split.self_sigma,
                Some(&split.self_dedcn),
            );
            debug_print_d4_gradient_if_requested(
                "pair_cross",
                gradient,
                &split.cross_sigma,
                Some(&split.cross_dedcn),
            );
        }
        Ok(())
    }
}

//============================================================================
// Standalone Functions (Direct Fortran Translation)
//============================================================================

/// Fortran triple energy scaling used in ATM loops (retained for `curvature.rs`).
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

fn dispersion_lattice(structure: &Structure) -> ([bool; 3], Array2<Real>) {
    let periodic = match structure.periodic {
        mctc::io::PeriodicBoundary::None => [false, false, false],
        mctc::io::PeriodicBoundary::Chain => [true, false, false],
        mctc::io::PeriodicBoundary::Slab => [true, true, false],
        mctc::io::PeriodicBoundary::Bulk => [true, true, true],
    };
    let lattice = structure.lattice.as_ref().map_or_else(
        || Array2::eye(3),
        |lat| Array2::from_shape_fn((3, 3), |(i, j)| lat.vectors[(i, j)]),
    );
    (periodic, lattice)
}

fn array2_to_flat(arr: ArrayView2<'_, Real>, mref: usize, nat: usize) -> Vec<Real> {
    let mut out = vec![0.0; nat * mref];
    for iat in 0..nat {
        let base = iat * mref;
        for iref in 0..mref {
            out[base + iref] = arr[[iref, iat]];
        }
    }
    out
}

fn flat_to_array2(flat: &[Real], mref: usize, nat: usize) -> Array2<Real> {
    let mut out = Array2::zeros((mref, nat));
    for iat in 0..nat {
        let base = iat * mref;
        for iref in 0..mref {
            out[[iref, iat]] = flat[base + iref];
        }
    }
    out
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
#[allow(dead_code)]
fn apply_dispersion_kernel_factorized_into(
    disp: &D4DispersionModel,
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
    disp: &D4DispersionModel,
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

        let nref_target = disp.reference_count(target_zp).min(mref);
        for jat in 0..nat {
            let source_zp = element_indices[jat];
            let nref_source = disp.reference_count(source_zp).min(mref);
            for iref in 0..nref_target {
                let mut acc = 0.0;
                for jref in 0..nref_source {
                    acc += disp.reference_c6(target_zp, source_zp, iref, jref) * gwvec[[jref, jat]];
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
    disp: &D4DispersionModel,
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

        let nref_target = disp.reference_count(target_zp).min(mref);
        for jat in 0..nat {
            let source_zp = element_indices[jat];
            let nref_source = disp.reference_count(source_zp).min(mref);
            for iref in 0..nref_target {
                let mut acc = 0.0;
                for jref in 0..nref_source {
                    acc += disp.reference_c6(target_zp, source_zp, iref, jref)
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
    model: &D4DispersionModel,
    structure: &Structure,
    cache: &mut DispersionCache,
) -> Result<()> {
    let nat = structure.natoms;
    let mref = model.max_reference_count();
    cache.ensure_standard_vvec_allocated(mref, nat);
    cache.element_indices_for(nat)?;
    cache.species_atoms_for(model.unique_vec().len())?;
    if cache.disp_contract_flat.len() != nat * mref {
        cache.disp_contract_flat.resize(nat * mref, 0.0);
    }

    let DispersionCache {
        pair_cache,
        disp_contract_flat,
        vvec,
        gw_flat,
        element_indices,
        species_atoms,
        ..
    } = cache;

    let vvec = vvec
        .as_mut()
        .expect("D4 cache allocation must provide vvec");

    if let Some(pairs) = pair_cache.as_ref().filter(|p| p.has_symmetric_adjacency()) {
        pairs.apply_factorized_flat(
            model,
            element_indices,
            species_atoms,
            gw_flat,
            1.0,
            disp_contract_flat,
            vvec,
            mref,
        );
        return Ok(());
    }

    Err(Error::InvalidInput(
        "D4 dispersion pair cache not available after update".to_string(),
    ))
}

/// Calculate the scalar pair dispersion kernel K_ij for standard D4.
///
/// This is the geometry/damping part of `get_dispersion_matrix`.  The dense
/// reference block is not stored because standard D4 has exactly
/// `D[a,i,b,j] = K[i,j] * C6ref[Z_i,Z_j,a,b]`.
#[inline(always)]
pub fn dispersion_kernel_entry(
    mol: &Structure,
    disp: &D4DispersionModel,
    param: &RationalDampingParameters,
    trans: &ndarray::Array2<Real>,
    cutoff: Real,
    element_indices: &[usize],
    iat: usize,
    jat: usize,
) -> Real {
    dispersion_kernel_entry_with_width(
        mol,
        disp,
        param,
        trans,
        cutoff,
        0.0,
        element_indices,
        iat,
        jat,
    )
}

/// DFT-D4 4.2.0 quintic switch, from `dftd4_cutoff::smooth_cutoff`.
/// Both first and second derivatives vanish at the switching boundaries.
/// Reference: <https://dftd4.github.io/dftd4/proc/smooth_cutoff.html>
#[inline]
fn smooth_cutoff(distance: Real, cutoff: Real, width: Real) -> (Real, Real) {
    if width == 0.0 {
        return (1.0, 0.0);
    }
    let width = width.min(cutoff);
    if distance <= cutoff - width {
        (1.0, 0.0)
    } else if distance >= cutoff {
        (0.0, 0.0)
    } else {
        let x = (cutoff - distance) / width;
        (
            x.powi(3) * (10.0 + x * (-15.0 + 6.0 * x)),
            -30.0 * x.powi(2) * (1.0 - x).powi(2) / width,
        )
    }
}

#[inline(always)]
fn dispersion_kernel_entry_with_width(
    mol: &Structure,
    disp: &D4DispersionModel,
    param: &RationalDampingParameters,
    trans: &ndarray::Array2<Real>,
    cutoff: Real,
    width: Real,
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
        d_e -= (param.s6 * t6 + param.s8 * rrij * t8) * smooth_cutoff(r2.sqrt(), cutoff, width).0;
    }

    d_e
}

/// Calculate the scalar pair dispersion kernel K_ij for standard D4.
///
/// This is the geometry/damping part of `get_dispersion_matrix`.  The dense
/// reference block is not stored because standard D4 has exactly
/// `D[a,i,b,j] = K[i,j] * C6ref[Z_i,Z_j,a,b]`.
pub fn fill_dispersion_kernel(
    mol: &Structure,
    disp: &D4DispersionModel,
    param: &RationalDampingParameters,
    trans: &ndarray::Array2<Real>,
    cutoff: Real,
    kernel: &mut ndarray::Array2<Real>,
) {
    let element_indices = disp.element_indices(mol);
    fill_dispersion_kernel_with_indices(mol, disp, param, trans, cutoff, &element_indices, kernel);
}

pub fn fill_dispersion_kernel_with_indices(
    mol: &Structure,
    disp: &D4DispersionModel,
    param: &RationalDampingParameters,
    trans: &ndarray::Array2<Real>,
    cutoff: Real,
    element_indices: &[usize],
    kernel: &mut ndarray::Array2<Real>,
) {
    fill_dispersion_kernel_with_width(
        mol,
        disp,
        param,
        trans,
        cutoff,
        0.0,
        element_indices,
        kernel,
    );
}

fn fill_dispersion_kernel_with_width(
    mol: &Structure,
    disp: &D4DispersionModel,
    param: &RationalDampingParameters,
    trans: &ndarray::Array2<Real>,
    cutoff: Real,
    width: Real,
    element_indices: &[usize],
    kernel: &mut ndarray::Array2<Real>,
) {
    let nat = mol.natoms;
    debug_assert_eq!(element_indices.len(), nat);
    kernel.fill(0.0);

    for iat in 0..nat {
        for jat in 0..=iat {
            let d_e = dispersion_kernel_entry_with_width(
                mol,
                disp,
                param,
                trans,
                cutoff,
                width,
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
pub fn fill_dispersion_matrix(
    mol: &Structure,
    disp: &D4DispersionModel,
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
            let nref_i = disp.reference_count(izp);
            let nref_j = disp.reference_count(jzp);
            let mref = dispmat.shape()[0];

            for iref in 0..nref_i.min(mref) {
                for jref in 0..nref_j.min(mref) {
                    // Fortran: dispmat(iref, iat, jref, jat) = dE * disp%c6(iref, jref, izp, jzp)
                    let c6_ref = disp.reference_c6(izp, jzp, iref, jref);
                    dispmat[[iref, iat, jref, jat]] = d_e * c6_ref;

                    // Fortran: dispmat(jref, jat, iref, iat) = dE * disp%c6(jref, iref, jzp, izp)
                    let c6_ref_sym = disp.reference_c6(jzp, izp, jref, iref);
                    dispmat[[jref, jat, iref, iat]] = d_e * c6_ref_sym;
                }
            }
        }
    }
}

/// Construct the dense D4S-rev pair matrix with the released screened kernel.
fn fill_screened_dispersion_matrix(
    mol: &Structure,
    disp: &D4DispersionModel,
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

            let nref_i = disp.reference_count(izp).min(mref);
            let nref_j = disp.reference_count(jzp).min(mref);
            for iref in 0..nref_i {
                for jref in 0..nref_j {
                    dispmat[[iref, iat, jref, jat]] =
                        pair_kernel * disp.reference_c6(izp, jzp, iref, jref);
                    dispmat[[jref, jat, iref, iat]] =
                        pair_kernel * disp.reference_c6(jzp, izp, jref, iref);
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
    if !env_flag_set("TB_DEBUG_D4_CACHE") {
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
    if let Some(pairs) = cache.pair_cache.as_ref() {
        eprintln!(
            "DBG_D4_CACHE iter=0 storage=kernel cn_norm={:.12e} cn1={:.12e} cn2={:.12e} k_norm={:.12e} k11={:.12e} k12={:.12e} k21={:.12e} k22={:.12e}",
            slice_norm(&cache.cn),
            slice_value(&cache.cn, 0),
            slice_value(&cache.cn, 1),
            pairs.kernel_norm(),
            pairs.kernel_entry(0, 0),
            pairs.kernel_entry(0, 1),
            pairs.kernel_entry(1, 0),
            pairs.kernel_entry(1, 1),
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
    if !env_flag_set("TB_DEBUG_D4_POT") {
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
    if !env_flag_set("TB_DEBUG_D4_DERIV") {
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
    if !env_flag_set("TB_DEBUG_D4_GRAD") {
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
    env_flag_set("TB_DEBUG_D4_PAIR_SPLIT")
}

fn d4_gradient_debug_enabled() -> bool {
    env_flag_set("TB_DEBUG_D4_GRAD")
}

fn d4_deriv_debug_enabled() -> bool {
    env_flag_set("TB_DEBUG_D4_DERIV")
}

fn normalized_charge_slice(charges: &[Real], nat: usize) -> Cow<'_, [Real]> {
    if charges.len() == nat {
        Cow::Borrowed(charges)
    } else {
        Cow::Owned(vec![0.0; nat])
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

mod runtime;
pub use runtime::EeqD4Result;

#[cfg(test)]
mod tests;
