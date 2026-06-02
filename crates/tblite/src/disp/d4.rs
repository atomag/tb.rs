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
use crate::hmatrix::{HlrMatrix, HlrOptions, HlrWorkspace};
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
fn reset_d4_nonsc_call_counts_for_tests() {
    D4_NONSC_ATOMWISE_ENERGY_CALLS.with(|calls| calls.set(0));
    D4_NONSC_DERIVATIVE_CALLS.with(|calls| calls.set(0));
}

#[cfg(test)]
fn d4_nonsc_atomwise_energy_call_count_for_tests() -> usize {
    D4_NONSC_ATOMWISE_ENERGY_CALLS.with(std::cell::Cell::get)
}

#[cfg(test)]
fn d4_nonsc_derivative_call_count_for_tests() -> usize {
    D4_NONSC_DERIVATIVE_CALLS.with(std::cell::Cell::get)
}

// Re-exports from dftd4
pub use dftd4::damping::RationalDampingParameters;
pub use dftd4::dispersion::RealspaceCutoff;
pub use dftd4::model::{dzeta, weight_cn, zeta, D4Model, D4QMod, D4SModel, DispersionModel};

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

    /// GFN1-xTB D4 parameters
    pub const GFN1_XTB: Self = Self {
        s6: 1.0000,
        s8: 2.4000,
        damping: RationalDampingParameters {
            s6: 1.0000,
            s8: 2.4000,
            s9: 1.0000,
            a1: 0.6300,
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
    /// Optional hierarchical low-rank scalar pair kernel [nat, nat].
    ///
    /// This is enabled only by `TB_D4_HLR`; the default path keeps the exact
    /// dense scalar kernel from the previous no-overhead D4 factorization.
    pub disp_kernel_hlr: Option<HlrMatrix>,
    /// Reusable HLR matvec workspace for the scalar pair kernel.
    pub disp_kernel_hlr_workspace: Option<HlrWorkspace>,
    /// Reusable row-major HLR input batch for D4 scalar-kernel matvecs.
    pub disp_kernel_hlr_input: Option<Vec<Real>>,
    /// Reusable row-major HLR output batch for D4 scalar-kernel matvecs.
    pub disp_kernel_hlr_output: Option<Vec<Real>>,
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

impl DispersionCache {
    /// Create new empty dispersion cache
    pub fn new(natoms: usize) -> Self {
        Self {
            cn: vec![0.0; natoms],
            dcndr: Array3::zeros((3, natoms, natoms)),
            dcnd_l: Array3::zeros((3, 3, natoms)),
            dispmat: None,
            disp_kernel: None,
            disp_kernel_hlr: None,
            disp_kernel_hlr_workspace: None,
            disp_kernel_hlr_input: None,
            disp_kernel_hlr_output: None,
            disp_contract: None,
            element_indices: Vec::new(),
            species_atoms: Vec::new(),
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
            last_ncoup: 0,
        }
    }

    /// Invalidate the charge-keyed cache when charges change
    fn invalidate_q_cache(&mut self) {
        self.cached_q = None;
        self.cached_weights_valid = false;
        self.cached_gwdcn = None;
        self.cached_c6 = None;
        self.cached_dc6dcn = None;
        self.cached_dc6dq = None;
        self.cached_weight_derivatives_valid = false;
        self.cached_gradient_state_valid = false;
        self.cached_full_vvec_valid = false;
    }

    /// Check if the given charge vector matches the cached charge vector
    fn q_matches_cache(&self, q: &[Real]) -> bool {
        self.cached_q
            .as_ref()
            .map(|cached| cached.as_slice() == q)
            .unwrap_or(false)
    }

    /// Ensure arrays are allocated with correct dimensions
    pub fn ensure_allocated(&mut self, mref: usize, nat: usize, ncoup: usize) {
        if ncoup == 1 {
            let dense_kernel_valid = self
                .disp_kernel
                .as_ref()
                .map(|a| a.shape() == &[nat, nat])
                .unwrap_or(false);
            let hlr_kernel_valid = self
                .disp_kernel_hlr
                .as_ref()
                .map(|a| a.nrows() == nat && a.ncols() == nat)
                .unwrap_or(false);
            if !dense_kernel_valid && !hlr_kernel_valid {
                // Avoid allocating the dense scalar kernel when the caller asked
                // for D4 HLR.  The update step will either keep the directly
                // built HLR operator or allocate the dense kernel only if HLR
                // fails the storage gate.
                if HlrOptions::from_env("TB_D4_HLR").is_some() {
                    self.disp_kernel = None;
                } else {
                    self.disp_kernel = Some(Array2::zeros((nat, nat)));
                }
                self.disp_kernel_hlr = None;
                self.disp_kernel_hlr_workspace = None;
                self.disp_kernel_hlr_input = None;
                self.disp_kernel_hlr_output = None;
                self.cached_full_vvec_valid = false;
            }
            if self
                .disp_contract
                .as_ref()
                .map(|a| a.shape() != &[mref, nat])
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
            if self
                .dispmat
                .as_ref()
                .map(|a| a.shape() != &[mref, nat, mref, nat])
                .unwrap_or(true)
            {
                self.dispmat = Some(Array4::zeros((mref, nat, mref, nat)));
                self.cached_full_vvec_valid = false;
            }
            self.disp_kernel = None;
            self.disp_kernel_hlr = None;
            self.disp_kernel_hlr_workspace = None;
            self.disp_kernel_hlr_input = None;
            self.disp_kernel_hlr_output = None;
            self.disp_contract = None;
            self.element_indices.clear();
            self.species_atoms.clear();
        }
        if self
            .vvec
            .as_ref()
            .map(|a| a.shape() != &[mref, nat, ncoup])
            .unwrap_or(true)
        {
            self.vvec = Some(Array3::zeros((mref, nat, ncoup)));
            self.cached_full_vvec_valid = false;
        }
        if self
            .gwvec
            .as_ref()
            .map(|a| a.shape() != &[mref, nat, ncoup])
            .unwrap_or(true)
        {
            self.gwvec = Some(Array3::zeros((mref, nat, ncoup)));
            self.cached_full_vvec_valid = false;
        }
        if self
            .dgwdq
            .as_ref()
            .map(|a| a.shape() != &[mref, nat, ncoup])
            .unwrap_or(true)
        {
            self.dgwdq = Some(Array3::zeros((mref, nat, ncoup)));
        }
        // Also ensure cached arrays are allocated
        if self
            .cached_gwdcn
            .as_ref()
            .map(|a| a.shape() != &[mref, nat, ncoup])
            .unwrap_or(true)
        {
            self.cached_gwdcn = Some(Array3::zeros((mref, nat, ncoup)));
        }
        if self
            .cached_c6
            .as_ref()
            .map(|a| a.shape() != &[nat, nat])
            .unwrap_or(true)
        {
            self.cached_c6 = Some(Array2::zeros((nat, nat)));
        }
        if self
            .cached_dc6dcn
            .as_ref()
            .map(|a| a.shape() != &[nat, nat])
            .unwrap_or(true)
        {
            self.cached_dc6dcn = Some(Array2::zeros((nat, nat)));
        }
        if self
            .cached_dc6dq
            .as_ref()
            .map(|a| a.shape() != &[nat, nat])
            .unwrap_or(true)
        {
            self.cached_dc6dq = Some(Array2::zeros((nat, nat)));
        }
        self.last_ncoup = ncoup;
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
        let mref = model.get_max_ref();
        let ncoup = model.ncoup();

        if self.cached_gradient_state_valid && self.q_matches_cache(q) {
            return true;
        }

        self.ensure_weight_state(model, structure, q, true);
        self.ensure_allocated(mref, nat, ncoup);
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
}

impl D4DispersionModel {
    fn as_model(&self) -> &dyn DispersionModel {
        match self {
            Self::D4(model) => model,
            Self::D4S(model) => model,
        }
    }

    fn as_d4(&self) -> Option<&D4Model> {
        match self {
            Self::D4(model) => Some(model),
            Self::D4S(_) => None,
        }
    }
}

/// Container for self-consistent D4 dispersion interactions
///
/// Reference: tblite/disp/d4.f90::d4_dispersion
#[derive(Debug)]
pub struct D4Dispersion {
    /// Parameters (backward compatibility)
    params: D4Parameters,
    /// Instance of the actual D4 dispersion model
    pub model: D4DispersionModel,
    /// Rational damping parameters
    pub param: RationalDampingParameters,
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

    /// Create D4 dispersion from GFN1 structure-based setup
    pub fn from_gfn1(structure: &Structure) -> Self {
        Self::new(D4Parameters::GFN1_XTB, structure, None)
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
        let element_indices = self.get_element_indices(structure);
        let model = self.model.as_model();

        let mut energies = Array1::zeros(nat);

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
                        let c9 = -self.param.s9 * (c6ij * c6ik * c6jk).abs().sqrt();

                        let r0ik = self.param.a1
                            * (3.0 * model.r4r2()[kzp] * model.r4r2()[izp]).sqrt()
                            + self.param.a2;
                        let r0jk = self.param.a1
                            * (3.0 * model.r4r2()[kzp] * model.r4r2()[jzp]).sqrt()
                            + self.param.a2;
                        let r0 = r0ij * r0ik * r0jk;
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

                            let fdmp = 1.0 / (1.0 + 6.0 * (r0 / r1).powf(self.param.alp / 3.0));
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

        if std::env::var_os("TB_DEBUG_D4_NONSC").is_some() {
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
        let (energy, _energies, gradient, sigma) =
            self.compute_nonsc_gradient_sigma_impl(structure, d4_cache, false)?;
        Ok((energy, gradient, sigma))
    }

    fn compute_nonsc_gradient_sigma_atomwise(
        &self,
        structure: &Structure,
        d4_cache: &DispersionCache,
    ) -> Result<(Real, Array1<Real>, Array2<Real>, Array2<Real>)> {
        let nat = structure.natoms;
        let (energy, energies, gradient, sigma) =
            self.compute_nonsc_gradient_sigma_impl(structure, d4_cache, true)?;
        Ok((
            energy,
            energies.unwrap_or_else(|| Array1::zeros(nat)),
            gradient,
            sigma,
        ))
    }

    fn compute_nonsc_gradient_sigma_impl(
        &self,
        structure: &Structure,
        d4_cache: &DispersionCache,
        collect_atomwise: bool,
    ) -> Result<(Real, Option<Array1<Real>>, Array2<Real>, Array2<Real>)> {
        let nat = structure.natoms;
        let energies = collect_atomwise.then(|| Array1::zeros(nat));
        let mut gradient = Array2::zeros((nat, 3));
        let mut sigma = Array2::zeros((3, 3));

        if nat < 2 || self.param.s9.abs() < f64::EPSILON {
            return Ok((0.0, energies, gradient, sigma));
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
        gradient += &pair_gradient;
        sigma += &pair_sigma;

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

        Ok((energy, energies, gradient, sigma))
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
        let element_indices = self.get_element_indices(structure);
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
                        let c9 = -self.param.s9 * (c6ij * c6ik * c6jk).abs().sqrt();
                        let r0ik = self.param.a1
                            * (3.0 * model.r4r2()[kzp] * model.r4r2()[izp]).sqrt()
                            + self.param.a2;
                        let r0jk = self.param.a1
                            * (3.0 * model.r4r2()[kzp] * model.r4r2()[jzp]).sqrt()
                            + self.param.a2;
                        let r0 = r0ij * r0ik * r0jk;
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
                            let fdmp = 1.0 / (1.0 + 6.0 * (r0 / r1).powf(self.param.alp / 3.0));
                            let ang = 0.375
                                * (r2ij + r2jk - r2ik)
                                * (r2ij - r2jk + r2ik)
                                * (-r2ij + r2jk + r2ik)
                                / r5
                                + 1.0 / r3;
                            let rr = ang * fdmp;
                            let dfdmp = -2.0
                                * self.param.alp
                                * (r0 / r1).powf(self.param.alp / 3.0)
                                * fdmp
                                * fdmp;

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

                            let pref_ij = c9 * (-dang_ij * fdmp + ang * dfdmp) / r2ij;
                            let pref_ik = c9 * (-dang_ik * fdmp + ang * dfdmp) / r2ik;
                            let pref_jk = c9 * (-dang_jk * fdmp + ang * dfdmp) / r2jk;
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
                                gradient[[iat, cart]] -= d_gij[cart] + d_gik[cart];
                                gradient[[jat, cart]] += d_gij[cart] - d_gjk[cart];
                                gradient[[kat, cart]] += d_gik[cart] + d_gjk[cart];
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

        // Get lattice points for dispersion matrix
        let lattr_disp =
            crate::cutoff::get_lattice_points_cutoff(&periodic, lat_arr.view(), self.cutoff.disp2)?;
        d4_cache.disp_lattice_points = Some(lattr_disp.clone());

        let element_indices = element_indices_for_model(structure, model);
        let species_atoms = species_atoms_for_indices(&element_indices, model.unique_vec().len());

        // Calculate dispersion storage.  Standard D4 needs only the scalar pair
        // kernel K_ij; the reference C6 block is applied lazily in the matvec.
        if ncoup == 1 {
            if let Some(options) = HlrOptions::from_env("TB_D4_HLR") {
                let coords = structure_coords(structure);
                let hlr = HlrMatrix::from_kernel(&coords, options, |iat, jat| {
                    get_dispersion_kernel_entry(
                        structure,
                        model,
                        &self.param,
                        &lattr_disp,
                        self.cutoff.disp2,
                        &element_indices,
                        iat,
                        jat,
                    )
                });
                let dense_entries = structure.natoms * structure.natoms;
                let force_hlr = std::env::var_os("TB_D4_HLR_FORCE").is_some();
                if force_hlr || hlr.storage_entries() < dense_entries {
                    d4_cache.disp_kernel_hlr = Some(hlr);
                    d4_cache.disp_kernel_hlr_workspace = Some(HlrWorkspace::new());
                    d4_cache.disp_kernel_hlr_input = Some(vec![0.0; mref * structure.natoms]);
                    d4_cache.disp_kernel_hlr_output = Some(vec![0.0; mref * structure.natoms]);
                    d4_cache.disp_kernel = None;
                } else {
                    d4_cache.disp_kernel_hlr = None;
                    d4_cache.disp_kernel_hlr_workspace = None;
                    d4_cache.disp_kernel_hlr_input = None;
                    d4_cache.disp_kernel_hlr_output = None;
                    if d4_cache.disp_kernel.is_none() {
                        d4_cache.disp_kernel =
                            Some(Array2::zeros((structure.natoms, structure.natoms)));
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
                }
            } else {
                d4_cache.disp_kernel_hlr = None;
                d4_cache.disp_kernel_hlr_workspace = None;
                d4_cache.disp_kernel_hlr_input = None;
                d4_cache.disp_kernel_hlr_output = None;
                if d4_cache.disp_kernel.is_none() {
                    d4_cache.disp_kernel =
                        Some(Array2::zeros((structure.natoms, structure.natoms)));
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
            }
            d4_cache.element_indices = element_indices;
            d4_cache.species_atoms = species_atoms;
        } else if let Some(ref mut dispmat) = d4_cache.dispmat {
            d4_cache.element_indices = element_indices;
            d4_cache.species_atoms = species_atoms;
            get_dispersion_matrix(
                structure,
                model,
                &self.param,
                &lattr_disp,
                self.cutoff.disp2,
                dispmat,
            );
        }

        debug_print_d4_cache_if_requested(d4_cache);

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

        Ok((cn.to_vec(), dcndr, dcnd_l))
    }

    #[cfg(test)]
    fn get_max_ref(&self) -> usize {
        self.model.as_model().get_max_ref()
    }

    /// Compute a debug snapshot for SCC D4 at an explicit atom-charge state.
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
            let element_indices = element_indices_for_model(structure, model);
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
            } else if let Some(ref kernel) = d4_cache.disp_kernel_hlr {
                let mut workspace = HlrWorkspace::new();
                let mut hlr_input = vec![0.0; mref * nat];
                let mut hlr_output = vec![0.0; mref * nat];
                apply_dispersion_kernel_hlr_factorized_into(
                    model,
                    &element_indices,
                    kernel,
                    &mut workspace,
                    &mut hlr_input,
                    &mut hlr_output,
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

    /// Get element indices for a structure
    fn get_element_indices(&self, structure: &Structure) -> Vec<usize> {
        let model = self.model.as_model();
        structure
            .elements
            .iter()
            .map(|e| {
                model
                    .unique_vec()
                    .iter()
                    .position(|&x| x == e.atomic_number())
                    .unwrap_or(0)
            })
            .collect()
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
        let element_indices = self.get_element_indices(structure);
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
                let r0ij = self.param.a1 * rrij.sqrt() + self.param.a2;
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

                    let t6 = 1.0 / (r2.powi(3) + r0ij.powi(6));
                    let t8 = 1.0 / (r2.powi(4) + r0ij.powi(8));
                    let d6 = -6.0 * r2.powi(2) * t6 * t6;
                    let d8 = -8.0 * r2.powi(3) * t8 * t8;
                    let edisp = self.param.s6 * t6 + self.param.s8 * rrij * t8;
                    let gdisp = self.param.s6 * d6 + self.param.s8 * rrij * d8;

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
                &gradient,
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

#[inline]
fn element_indices_for_model(mol: &Structure, disp: &dyn DispersionModel) -> Vec<usize> {
    mol.elements
        .iter()
        .map(|e| {
            disp.unique_vec()
                .iter()
                .position(|&x| x == e.atomic_number())
                .unwrap_or(0)
        })
        .collect()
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
/// D[a,i,b,j] = K[i,j] * C6ref[Z_i,Z_j,a,b].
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

fn structure_coords(mol: &Structure) -> Vec<[Real; 3]> {
    mol.positions.iter().map(|p| [p.x, p.y, p.z]).collect()
}

fn apply_standard_d4_cached_kernel_into(
    model: &dyn DispersionModel,
    structure: &Structure,
    cache: &mut DispersionCache,
) -> Result<()> {
    if cache.element_indices.len() != structure.natoms
        || cache.species_atoms.len() != model.unique_vec().len()
    {
        cache.element_indices = element_indices_for_model(structure, model);
        cache.species_atoms =
            species_atoms_for_indices(&cache.element_indices, model.unique_vec().len());
    }

    let DispersionCache {
        disp_kernel,
        disp_kernel_hlr,
        disp_kernel_hlr_workspace,
        disp_kernel_hlr_input,
        disp_kernel_hlr_output,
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

    if let Some(kernel) = disp_kernel_hlr.as_ref() {
        let workspace = disp_kernel_hlr_workspace
            .as_mut()
            .expect("D4 cache allocation must provide disp_kernel_hlr_workspace");
        let row_input = disp_kernel_hlr_input
            .as_mut()
            .expect("D4 cache allocation must provide disp_kernel_hlr_input");
        let row_output = disp_kernel_hlr_output
            .as_mut()
            .expect("D4 cache allocation must provide disp_kernel_hlr_output");
        apply_dispersion_kernel_hlr_factorized_with_species_into(
            model,
            element_indices,
            species_atoms,
            kernel,
            workspace,
            row_input,
            row_output,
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

fn apply_dispersion_kernel_hlr_factorized_into(
    disp: &dyn DispersionModel,
    element_indices: &[usize],
    kernel: &HlrMatrix,
    workspace: &mut HlrWorkspace,
    row_input: &mut Vec<Real>,
    row_output: &mut Vec<Real>,
    gwvec: ArrayView2<'_, Real>,
    alpha: Real,
    scratch: ArrayViewMut2<'_, Real>,
    vvec: ArrayViewMut2<'_, Real>,
) {
    let species_atoms = species_atoms_for_indices(element_indices, disp.unique_vec().len());
    apply_dispersion_kernel_hlr_factorized_with_species_into(
        disp,
        element_indices,
        &species_atoms,
        kernel,
        workspace,
        row_input,
        row_output,
        gwvec,
        alpha,
        scratch,
        vvec,
    );
}

fn apply_dispersion_kernel_hlr_factorized_with_species_into(
    disp: &dyn DispersionModel,
    element_indices: &[usize],
    species_atoms: &[Vec<usize>],
    kernel: &HlrMatrix,
    workspace: &mut HlrWorkspace,
    row_input: &mut Vec<Real>,
    row_output: &mut Vec<Real>,
    gwvec: ArrayView2<'_, Real>,
    alpha: Real,
    scratch: ArrayViewMut2<'_, Real>,
    mut vvec: ArrayViewMut2<'_, Real>,
) {
    let nat = element_indices.len();
    let mref = gwvec.shape()[0];

    debug_assert_eq!(kernel.nrows(), nat);
    debug_assert_eq!(kernel.ncols(), nat);
    debug_assert_eq!(gwvec.shape(), &[mref, nat]);
    debug_assert_eq!(scratch.shape(), &[mref, nat]);
    debug_assert_eq!(vvec.shape(), &[mref, nat]);
    debug_assert_eq!(species_atoms.len(), disp.unique_vec().len());

    vvec.fill(0.0);

    if nat == 0 || mref == 0 {
        return;
    }

    let active_ref_rows = species_atoms
        .iter()
        .enumerate()
        .filter(|(_, atoms)| !atoms.is_empty())
        .map(|(target_zp, _)| disp.get_ref_count(target_zp).min(mref))
        .sum::<usize>();
    if active_ref_rows == 0 {
        return;
    }

    let batch_len = active_ref_rows * nat;
    if row_input.len() != batch_len {
        row_input.resize(batch_len, 0.0);
    }
    if row_output.len() != batch_len {
        row_output.resize(batch_len, 0.0);
    }

    let mut batch_row = 0;
    for (target_zp, target_atoms) in species_atoms.iter().enumerate() {
        if target_atoms.is_empty() {
            continue;
        }

        let nref_target = disp.get_ref_count(target_zp).min(mref);
        if nref_target == 0 {
            continue;
        }
        for iref in 0..nref_target {
            let input_row = &mut row_input
                [row_major(batch_row + iref, 0, nat)..row_major(batch_row + iref + 1, 0, nat)];
            for jat in 0..nat {
                let source_zp = element_indices[jat];
                let nref_source = disp.get_ref_count(source_zp).min(mref);
                let mut acc = 0.0;
                for jref in 0..nref_source {
                    acc += disp.get_c6_ref(target_zp, source_zp, iref, jref) * gwvec[[jref, jat]];
                }
                input_row[jat] = acc;
            }
        }
        batch_row += nref_target;
    }

    row_output[..batch_len].fill(0.0);
    kernel.matmat_row_major_with_workspace(
        active_ref_rows,
        &row_input[..batch_len],
        &mut row_output[..batch_len],
        alpha,
        workspace,
    );

    let mut batch_row = 0;
    for (target_zp, target_atoms) in species_atoms.iter().enumerate() {
        if target_atoms.is_empty() {
            continue;
        }
        let nref_target = disp.get_ref_count(target_zp).min(mref);
        for iref in 0..nref_target {
            let output_row = &row_output
                [row_major(batch_row + iref, 0, nat)..row_major(batch_row + iref + 1, 0, nat)];
            for &iat in target_atoms {
                vvec[[iref, iat]] = output_row[iat];
            }
        }
        batch_row += nref_target;
    }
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
    let element_indices = element_indices_for_model(mol, disp);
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
    let element_indices: Vec<usize> = mol
        .elements
        .iter()
        .map(|e| {
            disp.unique_vec()
                .iter()
                .position(|&x| x == e.atomic_number())
                .unwrap_or(0)
        })
        .collect();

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
    if std::env::var_os("TB_DEBUG_D4_CACHE").is_none() {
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
    if let Some(kernel) = cache.disp_kernel_hlr.as_ref() {
        let stats = kernel.stats();
        eprintln!(
            "DBG_D4_CACHE iter=0 storage=hlr cn_norm={:.12e} cn1={:.12e} cn2={:.12e} dense_entries={} stored_entries={} lr_blocks={} dense_blocks={} max_rank={} max_resid={:.12e}",
            slice_norm(&cache.cn),
            slice_value(&cache.cn, 0),
            slice_value(&cache.cn, 1),
            kernel.dense_equivalent_entries(),
            kernel.storage_entries(),
            stats.low_rank_blocks,
            stats.dense_blocks,
            stats.max_rank,
            stats.max_certified_residual,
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
    if std::env::var_os("TB_DEBUG_D4_POT").is_none() {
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
    if std::env::var_os("TB_DEBUG_D4_DERIV").is_none() {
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
    if std::env::var_os("TB_DEBUG_D4_GRAD").is_none() {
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
    std::env::var_os("TB_DEBUG_D4_PAIR_SPLIT").is_some()
}

fn d4_gradient_debug_enabled() -> bool {
    std::env::var_os("TB_DEBUG_D4_GRAD").is_some()
}

fn d4_deriv_debug_enabled() -> bool {
    std::env::var_os("TB_DEBUG_D4_DERIV").is_some()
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
        d4_cache.ensure_weight_state(model, structure, q.as_ref(), false);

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
                    *energy += 0.5 * vvec[[iref, iat, 0]] * gwvec[[iref, iat, 0]];
                }
            }
            return Ok(());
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
            fallback_indices = self.get_element_indices(structure);
            fallback_indices.as_slice()
        };
        for iat in 0..nat {
            let izp = element_indices[iat];
            for jat in 0..nat {
                let jzp = element_indices[jat];
                for iref in 0..model.get_ref_count(izp).min(mref) {
                    for jref in 0..model.get_ref_count(jzp).min(mref) {
                        *energy += 0.5
                            * dispmat[[iref, iat, jref, jat]]
                            * gwvec[[iref, iat, jat]]
                            * gwvec[[jref, jat, iat]];
                    }
                }
            }
        }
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
            fallback_indices = self.get_element_indices(structure);
            fallback_indices.as_slice()
        };
        for iat in 0..nat {
            let izp = element_indices[iat];
            for jat in 0..nat {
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
}

impl D4Dispersion {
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
            d4_cache.disp_kernel.is_some() || d4_cache.disp_kernel_hlr.is_some()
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
                fallback_indices = self.get_element_indices(structure);
                fallback_indices.as_slice()
            };
            for iat in 0..nat {
                let izp = element_indices[iat];
                for jat in 0..structure.natoms {
                    let jzp = element_indices[jat];
                    for iref in 0..model.get_ref_count(izp).min(mref) {
                        for jref in 0..model.get_ref_count(jzp).min(mref) {
                            potential[iat] += dispmat[[iref, iat, jref, jat]]
                                * dgwdq[[iref, iat, jat]]
                                * gwvec[[jref, jat, iat]];
                        }
                    }
                }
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
            for iat in 0..nat {
                for iref in 0..mref {
                    potential[iat] += vvec[[iref, iat, 0]] * dgwdq[[iref, iat, 0]];
                }
            }
        }

        if ncoup == 1 && std::env::var_os("TB_DEBUG_D4_POT").is_some() {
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
                &potential,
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
    use std::{
        env,
        ffi::OsString,
        sync::{Mutex, MutexGuard},
    };

    static D4_HLR_ENV_LOCK: Mutex<()> = Mutex::new(());

    fn lock_d4_hlr_env() -> MutexGuard<'static, ()> {
        D4_HLR_ENV_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    struct D4HlrEnvGuard {
        hlr: Option<OsString>,
        force: Option<OsString>,
    }

    impl D4HlrEnvGuard {
        fn set(hlr: Option<&str>, force: Option<&str>) -> Self {
            let guard = Self {
                hlr: env::var_os("TB_D4_HLR"),
                force: env::var_os("TB_D4_HLR_FORCE"),
            };
            set_env_var("TB_D4_HLR", hlr);
            set_env_var("TB_D4_HLR_FORCE", force);
            guard
        }
    }

    impl Drop for D4HlrEnvGuard {
        fn drop(&mut self) {
            restore_env_var("TB_D4_HLR", self.hlr.take());
            restore_env_var("TB_D4_HLR_FORCE", self.force.take());
        }
    }

    fn set_env_var(key: &str, value: Option<&str>) {
        match value {
            Some(value) => env::set_var(key, value),
            None => env::remove_var(key),
        }
    }

    fn restore_env_var(key: &str, value: Option<OsString>) {
        match value {
            Some(value) => env::set_var(key, value),
            None => env::remove_var(key),
        }
    }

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
        let _env_lock = lock_d4_hlr_env();
        let _env = D4HlrEnvGuard::set(None, None);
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
    fn test_d4_hlr_force_builds_direct_operator_without_dense_kernel() {
        let _env_lock = lock_d4_hlr_env();
        let _env = D4HlrEnvGuard::set(Some("1"), Some("1"));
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
            d4_cache.disp_kernel_hlr.is_some(),
            "forced HLR should build the scalar kernel through HlrMatrix::from_kernel"
        );
        assert!(
            d4_cache.disp_kernel.is_none(),
            "forced HLR should not leave a dense scalar kernel allocated"
        );
        assert!(
            d4_cache.dispmat.is_none(),
            "standard ncoup=1 D4 should not materialize the 4-D dispmat"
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
        let element_indices = element_indices_for_model(&structure, model);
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

        let coords = structure_coords(&structure);
        let dense_values: Vec<Real> = kernel.iter().copied().collect();
        let hlr = HlrMatrix::from_dense(
            &coords,
            &dense_values,
            HlrOptions {
                leaf_size: 2,
                eta: 2.0,
                max_rank: nat,
                rel_tol: 1.0e-14,
                abs_tol: 1.0e-14,
                min_compress_entries: 1,
                min_compression_ratio: 1.0,
            },
        );
        let mut workspace = HlrWorkspace::new();
        let mut hlr_v = Array2::zeros((mref, nat));
        let mut hlr_scratch = Array2::zeros((mref, nat));
        let mut hlr_input = vec![0.0; mref * nat];
        let mut hlr_output = vec![0.0; mref * nat];
        let species_atoms = species_atoms_for_indices(&element_indices, model.unique_vec().len());
        let active_ref_rows = species_atoms
            .iter()
            .enumerate()
            .filter(|(_, atoms)| !atoms.is_empty())
            .map(|(target_zp, _)| model.get_ref_count(target_zp).min(mref))
            .sum::<usize>();
        assert!(
            active_ref_rows > mref,
            "test fixture should exercise cross-species HLR batching"
        );
        apply_dispersion_kernel_hlr_factorized_into(
            model,
            &element_indices,
            &hlr,
            &mut workspace,
            &mut hlr_input,
            &mut hlr_output,
            gwvec,
            1.0,
            hlr_scratch.view_mut(),
            hlr_v.view_mut(),
        );
        assert_eq!(hlr_input.len(), active_ref_rows * nat);
        assert_eq!(hlr_output.len(), active_ref_rows * nat);
        let max_hlr_diff = dense_v
            .iter()
            .zip(hlr_v.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_hlr_diff <= 1.0e-12 * scale,
            "HLR D4 matvec differs from dense dispmat: max_diff={max_hlr_diff:e}, scale={scale:e}"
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

    fn synthetic_mixed_structure(nat: usize) -> Structure {
        let mut elements = Vec::with_capacity(nat);
        let mut positions = Vec::with_capacity(nat);
        let choices = [
            Element::Carbon,
            Element::Nitrogen,
            Element::Oxygen,
            Element::Hydrogen,
        ];
        for i in 0..nat {
            elements.push(choices[i % choices.len()]);
            let t = i as Real;
            positions.push(Point3::new(
                1.75 * (i % 16) as Real,
                1.60 * ((i / 16) % 16) as Real,
                1.45 * (i / 256) as Real + 0.05 * (t * 0.37).sin(),
            ));
        }
        Structure::new(elements, positions).unwrap()
    }

    #[test]
    #[ignore]
    fn experiment_d4_kernel_factorization_work_and_time() {
        use std::time::Instant;

        let structure = synthetic_mixed_structure(192);
        let d4 = D4Dispersion::from_gfn2(&structure);
        let mut cache = ContainerCache::new();
        d4.update_with_cache(&structure, &mut cache).unwrap();
        let d4_cache = cache
            .raw
            .as_mut()
            .and_then(|raw| raw.downcast_mut::<DispersionCache>())
            .expect("typed D4 cache");
        let model = d4.model.as_model();
        let nat = structure.natoms;
        let mref = model.get_max_ref();
        let q = vec![0.0; nat];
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
        let element_indices = element_indices_for_model(&structure, model);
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

        let reps = 8;
        let dense_start = Instant::now();
        for _ in 0..reps {
            apply_dispmat_fortran(&dense, gwvec, 1.0, dense_v.view_mut());
        }
        let dense_elapsed = dense_start.elapsed();

        let kernel_start = Instant::now();
        for _ in 0..reps {
            apply_dispersion_kernel_factorized_into(
                model,
                &element_indices,
                &kernel,
                gwvec,
                1.0,
                scratch.view_mut(),
                kernel_v.view_mut(),
            );
        }
        let kernel_elapsed = kernel_start.elapsed();

        let dense_entries = mref * nat * mref * nat;
        let kernel_entries = nat * nat;
        let dense_bytes = dense_entries * std::mem::size_of::<Real>();
        let kernel_bytes = kernel_entries * std::mem::size_of::<Real>();
        let dense_work = nat * nat * mref * mref;
        let factored_work = model.unique_vec().len() * nat * mref * mref + nat * nat * mref;
        eprintln!(
            "D4_KERNEL_EXPERIMENT nat={nat} mref={mref} nspecies={} dense_entries={dense_entries} kernel_entries={kernel_entries} dense_bytes={dense_bytes} kernel_bytes={kernel_bytes} dense_work={dense_work} factored_work={factored_work} dense_ms={:.3} kernel_ms={:.3} speedup={:.3} max_diff={:.3e}",
            model.unique_vec().len(),
            dense_elapsed.as_secs_f64() * 1.0e3,
            kernel_elapsed.as_secs_f64() * 1.0e3,
            dense_elapsed.as_secs_f64() / kernel_elapsed.as_secs_f64(),
            max_diff,
        );
        assert!(max_diff < 1.0e-10);
        assert!(kernel_entries < dense_entries);
        assert!(factored_work < dense_work);
    }

    fn real_fixture_structure(path: &str) -> Structure {
        let text = std::fs::read_to_string(path)
            .or_else(|_| std::fs::read_to_string(format!("../../{path}")))
            .or_else(|_| std::fs::read_to_string(format!("../{path}")))
            .expect("read xyz fixture");
        let mut lines = text.lines();
        let nat: usize = lines
            .next()
            .expect("xyz atom count")
            .trim()
            .parse()
            .expect("xyz nat");
        let _comment = lines.next();
        let mut elements = Vec::with_capacity(nat);
        let mut positions = Vec::with_capacity(nat);
        for line in lines.take(nat) {
            let mut fields = line.split_whitespace();
            let sym = fields.next().expect("element symbol");
            let x: Real = fields.next().expect("x").parse().expect("x parse");
            let y: Real = fields.next().expect("y").parse().expect("y parse");
            let z: Real = fields.next().expect("z").parse().expect("z parse");
            let element = match sym {
                "H" => Element::Hydrogen,
                "C" => Element::Carbon,
                "N" => Element::Nitrogen,
                "O" => Element::Oxygen,
                "F" => Element::Fluorine,
                "P" => Element::Phosphorus,
                "S" => Element::Sulfur,
                "Cl" => Element::Chlorine,
                "Br" => Element::Bromine,
                "I" => Element::Iodine,
                _ => panic!("unsupported fixture element symbol: {sym}"),
            };
            elements.push(element);
            positions.push(Point3::new(x, y, z));
        }
        Structure::new(elements, positions).unwrap()
    }

    fn replicate_real_fixture(
        base: &Structure,
        nx: usize,
        ny: usize,
        nz: usize,
        spacing: Real,
    ) -> Structure {
        let mut elements = Vec::with_capacity(base.natoms * nx * ny * nz);
        let mut positions = Vec::with_capacity(base.natoms * nx * ny * nz);
        for ix in 0..nx {
            for iy in 0..ny {
                for iz in 0..nz {
                    let shift = [
                        spacing * ix as Real,
                        spacing * iy as Real,
                        spacing * iz as Real,
                    ];
                    for (elem, pos) in base.elements.iter().zip(base.positions.iter()) {
                        elements.push(*elem);
                        positions.push(Point3::new(
                            pos.x + shift[0],
                            pos.y + shift[1],
                            pos.z + shift[2],
                        ));
                    }
                }
            }
        }
        Structure::new(elements, positions).unwrap()
    }

    #[test]
    #[ignore]
    fn experiment_d4_hlr_real_fixtures() {
        use std::time::Instant;

        let water = real_fixture_structure("bench_data/water.xyz");
        let ethanol = real_fixture_structure("bench_data/ethanol.xyz");
        let caffeine = real_fixture_structure("bench_data/caffeine.xyz");
        let cases = vec![
            ("water", water),
            ("ethanol", ethanol),
            ("caffeine", caffeine.clone()),
            (
                "caffeine_2x2x2",
                replicate_real_fixture(&caffeine, 2, 2, 2, 12.0),
            ),
            (
                "caffeine_3x3x2",
                replicate_real_fixture(&caffeine, 3, 3, 2, 12.0),
            ),
        ];

        for (name, structure) in cases {
            let d4 = D4Dispersion::from_gfn2(&structure);
            let mut cache = ContainerCache::new();
            let update_start = Instant::now();
            d4.update_with_cache(&structure, &mut cache).unwrap();
            let update_ms = update_start.elapsed().as_secs_f64() * 1.0e3;
            let d4_cache = cache
                .raw
                .as_mut()
                .and_then(|raw| raw.downcast_mut::<DispersionCache>())
                .expect("typed D4 cache");
            let model = d4.model.as_model();
            let nat = structure.natoms;
            let mref = model.get_max_ref();
            let q: Vec<Real> = (0..nat)
                .map(|i| 0.05 * ((i as Real) * 0.37).sin())
                .collect();
            let mut gwvec3 = Array3::zeros((mref, nat, model.ncoup()));
            model.weight_references(&structure, &d4_cache.cn, &q, &mut gwvec3, None, None);
            let gwvec = gwvec3.index_axis(Axis(2), 0);
            let kernel = d4_cache.disp_kernel.as_ref().expect("standard D4 kernel");
            let element_indices = element_indices_for_model(&structure, model);

            let options = HlrOptions {
                leaf_size: 64,
                eta: 1.5,
                max_rank: 32,
                rel_tol: 1.0e-12,
                abs_tol: 1.0e-14,
                min_compress_entries: 512,
                min_compression_ratio: 0.90,
            };
            let coords = structure_coords(&structure);
            let dense_values: Vec<Real> = kernel.iter().copied().collect();
            let build_start = Instant::now();
            let hlr = HlrMatrix::from_dense(&coords, &dense_values, options);
            let build_ms = build_start.elapsed().as_secs_f64() * 1.0e3;
            let stats = hlr.stats().clone();

            let mut exact_v = Array2::zeros((mref, nat));
            let mut hlr_v = Array2::zeros((mref, nat));
            let mut exact_scratch = Array2::zeros((mref, nat));
            let mut hlr_scratch = Array2::zeros((mref, nat));
            let mut workspace = HlrWorkspace::new();
            let mut hlr_input = vec![0.0; mref * nat];
            let mut hlr_output = vec![0.0; mref * nat];

            apply_dispersion_kernel_factorized_into(
                model,
                &element_indices,
                kernel,
                gwvec,
                1.0,
                exact_scratch.view_mut(),
                exact_v.view_mut(),
            );
            apply_dispersion_kernel_hlr_factorized_into(
                model,
                &element_indices,
                &hlr,
                &mut workspace,
                &mut hlr_input,
                &mut hlr_output,
                gwvec,
                1.0,
                hlr_scratch.view_mut(),
                hlr_v.view_mut(),
            );
            let max_diff = exact_v
                .iter()
                .zip(hlr_v.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);

            let reps = if nat <= 32 {
                1000
            } else if nat <= 256 {
                100
            } else {
                20
            };
            let exact_start = Instant::now();
            for _ in 0..reps {
                apply_dispersion_kernel_factorized_into(
                    model,
                    &element_indices,
                    kernel,
                    gwvec,
                    1.0,
                    exact_scratch.view_mut(),
                    exact_v.view_mut(),
                );
            }
            let exact_ms = exact_start.elapsed().as_secs_f64() * 1.0e3;

            let hlr_start = Instant::now();
            for _ in 0..reps {
                apply_dispersion_kernel_hlr_factorized_into(
                    model,
                    &element_indices,
                    &hlr,
                    &mut workspace,
                    &mut hlr_input,
                    &mut hlr_output,
                    gwvec,
                    1.0,
                    hlr_scratch.view_mut(),
                    hlr_v.view_mut(),
                );
            }
            let hlr_ms = hlr_start.elapsed().as_secs_f64() * 1.0e3;
            let dense_entries = nat * nat;

            eprintln!(
                "REAL_D4_HLR name={name} nat={nat} mref={mref} reps={reps} update_ms={update_ms:.3} hlr_build_ms={build_ms:.3} dense_entries={dense_entries} hlr_stored={} dense_blocks={} low_rank_blocks={} max_rank={} residual={:.3e} exact_apply_ms={:.3} hlr_apply_ms={:.3} speedup={:.3} max_diff={:.3e}",
                hlr.storage_entries(),
                stats.dense_blocks,
                stats.low_rank_blocks,
                stats.max_rank,
                stats.max_certified_residual,
                exact_ms,
                hlr_ms,
                exact_ms / hlr_ms,
                max_diff,
            );
            assert!(
                max_diff <= 1.0e-9,
                "D4 HLR parity failed for {name}: {max_diff:e}"
            );
        }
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
}

#[cfg(test)]
#[path = "test_dispersion.rs"]
mod test_dispersion;
