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
use crate::scf::info::PotentialInfo;
use crate::wavefunction::Wavefunction;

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
    /// Dispersion matrix [mref, nat, mref, nat]
    pub dispmat: Option<Array4<Real>>,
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
            vvec: None,
            gwvec: None,
            dgwdq: None,
            debug_potential_calls: 0,
            cached_q: None,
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
        if self
            .dispmat
            .as_ref()
            .map(|a| a.shape() != &[mref, nat, mref, nat])
            .unwrap_or(true)
        {
            self.dispmat = Some(Array4::zeros((mref, nat, mref, nat)));
            self.cached_full_vvec_valid = false;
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

        self.ensure_allocated(mref, nat, ncoup);

        // Check if we have a cache hit
        if self.q_matches_cache(q) && self.cached_gradient_state_valid {
            // Cache hit - values are already valid
            return true;
        }

        // Cache miss - need to recompute
        // Update cached_q
        self.cached_q = Some(q.to_vec());

        // Get mutable references to the cache arrays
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

        // Compute weight references and derivatives
        self.cached_full_vvec_valid = false;
        model.weight_references(structure, &self.cn, q, gwvec, Some(gwdcn), Some(dgwdq));
        self.cached_weight_derivatives_valid = true;

        // Compute C6 and derivatives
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

        if std::env::var_os("CTB_DEBUG_D4_NONSC").is_some() {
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
        let nat = structure.natoms;
        let mut gradient = Array2::zeros((nat, 3));
        let mut sigma = Array2::zeros((3, 3));

        if nat < 2 || self.param.s9.abs() < f64::EPSILON {
            return Ok((0.0, gradient, sigma));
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

        let (energy, pair_gradient, pair_sigma, dedcn) =
            self.get_atm_dispersion_derivs(structure, &trans, &c6, &dc6dcn, &dc6dq)?;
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

        Ok((energy, gradient, sigma))
    }

    fn get_atm_dispersion_derivs(
        &self,
        structure: &Structure,
        trans: &Array2<Real>,
        c6: &Array2<Real>,
        dc6dcn: &Array2<Real>,
        dc6dq: &Array2<Real>,
    ) -> Result<(Real, Array2<Real>, Array2<Real>, Array1<Real>)> {
        let nat = structure.natoms;
        let mut energy = 0.0;
        let mut gradient = Array2::zeros((nat, 3));
        let mut sigma = Array2::zeros((3, 3));
        let mut dedcn = Array1::zeros(nat);
        if nat < 2 || self.param.s9.abs() < f64::EPSILON {
            return Ok((energy, gradient, sigma, dedcn));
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

        Ok((energy, gradient, sigma, dedcn))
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

        // Calculate dispersion matrix
        if let Some(ref mut dispmat) = d4_cache.dispmat {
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

    /// Get maximum reference count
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
            if let Some(ref dispmat) = d4_cache.dispmat {
                apply_dispmat_fortran(dispmat, gwvec3.index_axis(Axis(2), 0), 1.0, vvec.view_mut());
            }
        }
        let gwvec = gwvec3.index_axis(Axis(2), 0).to_owned();
        let gwdcn = gwdcn3.index_axis(Axis(2), 0).to_owned();
        let dgwdq = dgwdq3.index_axis(Axis(2), 0).to_owned();
        let vvec_eff = &vvec * &dgwdq;
        let vat = vvec_eff.sum_axis(ndarray::Axis(0));

        let (pair_gradient, pair_sigma, dedcn) =
            self.get_dispersion2_derivs(structure, &c6, &dc6dcn)?;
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
    ) -> Result<(Array2<Real>, Array2<Real>, Array1<Real>)> {
        let nat = structure.natoms;
        let mut gradient = Array2::zeros((nat, 3));
        let mut sigma = Array2::zeros((3, 3));
        let mut dedcn = Array1::zeros(nat);
        self.get_dispersion2_derivs_into(
            structure,
            c6,
            dc6dcn,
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

        let lat_arr = get_lat_arr(&structure.lattice);
        let lattr =
            crate::cutoff::get_lattice_points_cutoff(&periodic, lat_arr.view(), self.cutoff.disp2)?;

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
    if std::env::var_os("CTB_DEBUG_D4_CACHE").is_none() {
        return;
    }
    let Some(dispmat) = cache.dispmat.as_ref() else {
        return;
    };
    eprintln!(
        "DBG_D4_CACHE iter=0 cn_norm={:.12e} cn1={:.12e} cn2={:.12e} dm_norm={:.12e} dm1111={:.12e} dm1112={:.12e} dm1121={:.12e} dm2222={:.12e}",
        slice_norm(&cache.cn),
        slice_value(&cache.cn, 0),
        slice_value(&cache.cn, 1),
        array4_norm(dispmat),
        array4_value(dispmat, 0, 0, 0, 0),
        array4_value(dispmat, 0, 0, 0, 1),
        array4_value(dispmat, 0, 0, 1, 0),
        array4_value(dispmat, 1, 1, 1, 1),
    );
}

fn debug_print_d4_potential_if_requested(
    iter: usize,
    q: &[Real],
    gwvec: &Array2<Real>,
    dgwdq: &Array2<Real>,
    vvec: &Array2<Real>,
    potential: &Array1<Real>,
) {
    if std::env::var_os("CTB_DEBUG_D4_POT").is_none() {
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
    if std::env::var_os("CTB_DEBUG_D4_DERIV").is_none() {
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
    if std::env::var_os("CTB_DEBUG_D4_GRAD").is_none() {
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
    std::env::var_os("CTB_DEBUG_D4_PAIR_SPLIT").is_some()
}

fn d4_gradient_debug_enabled() -> bool {
    std::env::var_os("CTB_DEBUG_D4_GRAD").is_some()
}

fn d4_deriv_debug_enabled() -> bool {
    std::env::var_os("CTB_DEBUG_D4_DERIV").is_some()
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

    /// Evaluate selfconsistent energy of the dispersion correction
    ///
    /// Reference: tblite/disp/d4.f90::get_energy
    fn get_energy(
        &self,
        _ctx: &Context,
        structure: &Structure,
        cache: &mut ContainerCache,
        wavefunction: &Wavefunction,
    ) -> Result<Real> {
        Ok(self
            .get_energy_energies(_ctx, structure, cache, wavefunction)?
            .sum())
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
        d4_cache.ensure_allocated(mref, nat, ncoup);
        let q = wavefunction_charge_slice(wavefunction, nat);

        // Use cached state if q matches, otherwise compute and cache
        if !d4_cache.q_matches_cache(q.as_ref()) {
            // Cache miss - need to compute gwvec
            d4_cache.invalidate_q_cache();
            d4_cache.cached_q = Some(q.as_ref().to_vec());
            let gwvec = d4_cache
                .gwvec
                .as_mut()
                .expect("D4 cache allocation must provide gwvec");
            model.weight_references(structure, &d4_cache.cn, q.as_ref(), gwvec, None, None);
        }
        // Cache hit - gwvec is already valid for this q

        if let Some(ref dispmat) = d4_cache.dispmat {
            let gwvec = d4_cache
                .gwvec
                .as_ref()
                .expect("D4 cache allocation must provide gwvec");

            let mut energies = Array1::zeros(nat);
            if ncoup > 1 {
                let element_indices = self.get_element_indices(structure);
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
            } else {
                if !d4_cache.cached_full_vvec_valid {
                    let vvec = d4_cache
                        .vvec
                        .as_mut()
                        .expect("D4 cache allocation must provide vvec");
                    apply_dispmat_fortran(
                        dispmat,
                        gwvec.index_axis(Axis(2), 0),
                        1.0,
                        vvec.index_axis_mut(Axis(2), 0),
                    );
                    d4_cache.cached_full_vvec_valid = true;
                }

                let vvec = d4_cache
                    .vvec
                    .as_ref()
                    .expect("D4 cache allocation must provide vvec");
                for iat in 0..nat {
                    for iref in 0..mref {
                        energies[iat] += 0.5 * vvec[[iref, iat, 0]] * gwvec[[iref, iat, 0]];
                    }
                }
            }
            return Ok(energies);
        }

        Err(Error::InvalidInput(
            "D4 dispersion matrix cache not available after update".to_string(),
        ))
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
            self.get_dispersion2_derivs_into(structure, c6, dc6dcn, gradient, sigma, &mut dedcn)?;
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
        d4_cache.ensure_allocated(mref, structure.natoms, ncoup);
        let q = wavefunction_charge_slice(wavefunction, structure.natoms);

        // First check if dispmat exists and compute weight references if needed
        let dispmat_exists = d4_cache.dispmat.is_some();

        if !dispmat_exists {
            return Err(Error::InvalidInput(
                "D4 dispersion matrix cache not available after update".to_string(),
            ));
        }

        d4_cache.debug_potential_calls += 1;
        let debug_iter = d4_cache.debug_potential_calls;

        // Check if we need to compute or if cache is valid
        // Note: get_energy only computes gwvec, not gwdcn/dgwdq
        // So we need to compute if q changed OR if gwdcn/dgwdq are not available
        let cache_hit = d4_cache.q_matches_cache(q.as_ref());
        let has_gwdcn_dgwdq = d4_cache.cached_weight_derivatives_valid;

        if !cache_hit || !has_gwdcn_dgwdq {
            // Cache miss or incomplete - need to compute
            if !cache_hit {
                d4_cache.invalidate_q_cache();
                d4_cache.cached_q = Some(q.as_ref().to_vec());
            }

            // Ensure arrays are allocated
            d4_cache.ensure_allocated(mref, structure.natoms, ncoup);

            let gwvec = d4_cache
                .gwvec
                .as_mut()
                .expect("D4 cache allocation must provide gwvec");
            let gwdcn = d4_cache
                .cached_gwdcn
                .as_mut()
                .expect("D4 cache allocation must provide cached_gwdcn");
            let dgwdq = d4_cache
                .dgwdq
                .as_mut()
                .expect("D4 cache allocation must provide dgwdq");
            d4_cache.cached_full_vvec_valid = false;
            model.weight_references(
                structure,
                &d4_cache.cn,
                q.as_ref(),
                gwvec,
                Some(gwdcn),
                Some(dgwdq),
            );
            d4_cache.cached_weight_derivatives_valid = true;
        }
        // Now cache is guaranteed to have valid gwvec, gwdcn, dgwdq

        // Now borrow dispmat separately after weight_references computation is done
        let dispmat = d4_cache.dispmat.as_ref().expect("dispmat must exist");

        let gwvec = d4_cache
            .gwvec
            .as_ref()
            .expect("D4 cache allocation must provide gwvec");
        let dgwdq = d4_cache
            .dgwdq
            .as_ref()
            .expect("D4 cache allocation must provide dgwdq");
        if ncoup > 1 {
            let element_indices = self.get_element_indices(structure);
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
                let vvec = d4_cache
                    .vvec
                    .as_mut()
                    .expect("D4 cache allocation must provide vvec");
                apply_dispmat_fortran(
                    dispmat,
                    gwvec.index_axis(Axis(2), 0),
                    1.0,
                    vvec.index_axis_mut(Axis(2), 0),
                );
                d4_cache.cached_full_vvec_valid = true;
            }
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

        if ncoup == 1 && std::env::var_os("CTB_DEBUG_D4_POT").is_some() {
            let vvec = d4_cache
                .vvec
                .as_ref()
                .expect("D4 cache allocation must provide vvec");
            let vvec0 = vvec.index_axis(Axis(2), 0);
            let dgwdq0 = dgwdq.index_axis(Axis(2), 0);
            let gwvec0 = gwvec.index_axis(Axis(2), 0);
            let vvec_eff = &vvec0 * &dgwdq0;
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
}

#[cfg(test)]
#[path = "test_dispersion.rs"]
mod test_dispersion;
