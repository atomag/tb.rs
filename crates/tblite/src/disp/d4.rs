//! D4 dispersion correction implementation (direct translation from Fortran)
//!
//! Reference: tblite/src/tblite/disp/d4.f90
//!
//! This module provides the self-consistent DFT-D4 dispersion correction,
//! exactly as implemented in the Fortran tblite library.

use mctc::env::Real;
use mctc::io::Structure;
use ndarray::{Array1, Array2, Array3, Array4};

use crate::context::Context;
use crate::disp::r#type::DispersionType;
use crate::error::{Error, Result};
use crate::wavefunction::Wavefunction;

// Re-exports from dftd4
pub use dftd4::damping::RationalDampingParameters;
pub use dftd4::dispersion::RealspaceCutoff;
pub use dftd4::model::{dzeta, weight_cn, zeta, D4Model, D4QMod};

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
        s8: 0.9499,
        damping: RationalDampingParameters {
            s6: 1.0000,
            s8: 0.9499,
            s9: 1.0000,
            a1: 0.9448,
            a2: 8.9700,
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
    pub dcndL: Array3<Real>,
    /// Dispersion matrix [mref, nat, mref, nat]
    pub dispmat: Option<Array4<Real>>,
    /// Potential vectors [mref, nat]
    pub vvec: Option<Array2<Real>>,
    /// Weighted references [mref, nat]
    pub gwvec: Option<Array2<Real>>,
    /// Derivative of weighted references w.r.t. charge [mref, nat]
    pub dgwdq: Option<Array2<Real>>,
}

impl DispersionCache {
    /// Create new empty dispersion cache
    pub fn new(natoms: usize) -> Self {
        Self {
            cn: vec![0.0; natoms],
            dcndr: Array3::zeros((3, natoms, natoms)),
            dcndL: Array3::zeros((3, 3, natoms)),
            dispmat: None,
            vvec: None,
            gwvec: None,
            dgwdq: None,
        }
    }

    /// Ensure arrays are allocated with correct dimensions
    pub fn ensure_allocated(&mut self, mref: usize, nat: usize) {
        if self
            .dispmat
            .as_ref()
            .map(|a| a.shape() != &[mref, nat, mref, nat])
            .unwrap_or(true)
        {
            self.dispmat = Some(Array4::zeros((mref, nat, mref, nat)));
        }
        if self
            .vvec
            .as_ref()
            .map(|a| a.shape() != &[mref, nat])
            .unwrap_or(true)
        {
            self.vvec = Some(Array2::zeros((mref, nat)));
        }
        if self
            .gwvec
            .as_ref()
            .map(|a| a.shape() != &[mref, nat])
            .unwrap_or(true)
        {
            self.gwvec = Some(Array2::zeros((mref, nat)));
        }
        if self
            .dgwdq
            .as_ref()
            .map(|a| a.shape() != &[mref, nat])
            .unwrap_or(true)
        {
            self.dgwdq = Some(Array2::zeros((mref, nat)));
        }
    }
}

//============================================================================
// D4 Dispersion Type
//============================================================================

/// Container for self-consistent D4 dispersion interactions
///
/// Reference: tblite/disp/d4.f90::d4_dispersion
#[derive(Debug)]
pub struct D4Dispersion {
    /// Parameters (backward compatibility)
    params: D4Parameters,
    /// Instance of the actual D4 dispersion model
    pub model: D4Model,
    /// Rational damping parameters
    pub param: RationalDampingParameters,
    /// Selected real space cutoffs for this instance
    pub cutoff: RealspaceCutoff,
    /// Cached data between runs
    cache: DispersionCache,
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
        let cache = DispersionCache::new(structure.natoms);

        Self {
            params,
            model,
            param,
            cutoff,
            cache,
        }
    }

    /// Create D4 dispersion with default parameters
    pub fn default(structure: &Structure) -> Self {
        Self::new(D4Parameters::default(), structure, None)
    }

    /// Create D4 dispersion from GFN2 structure-based setup
    pub fn from_gfn2(structure: &Structure) -> Self {
        Self::new(D4Parameters::GFN2_XTB, structure, None)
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
        let cache = DispersionCache::new(structure.natoms);

        Self {
            params: D4Parameters::new(s6, s8, param),
            model,
            param,
            cutoff,
            cache,
        }
    }

    //========================================================================
    // Public Accessors
    //========================================================================

    /// Get the D4 model reference
    pub fn model(&self) -> &D4Model {
        &self.model
    }

    /// Get the parameters reference (backward compatibility)
    pub fn params(&self) -> &D4Parameters {
        &self.params
    }

    /// Get the cache reference
    pub fn cache(&self) -> &DispersionCache {
        &self.cache
    }

    /// Get mutable cache
    pub fn cache_mut(&mut self) -> &mut DispersionCache {
        &mut self.cache
    }

    /// Compute dispersion energy (backward compatibility)
    fn compute_dispersion(&self, structure: &Structure) -> Result<f64> {
        if structure.natoms < 2 {
            return Ok(0.0);
        }

        let cutoff = dftd4::dispersion::RealspaceCutoff::default();
        let params = self.params.damping();
        let pair =
            dftd4::dispersion::compute_dispersion_energy(structure, &self.model, &params, &cutoff);

        Ok(pair.total)
    }

    //========================================================================
    // Core Methods (Direct Fortran Translation)
    //========================================================================

    /// Update dispersion cache
    ///
    /// Reference: tblite/disp/d4.f90::update
    pub fn update(&mut self, structure: &Structure) -> Result<()> {
        let nat = structure.natoms;
        let mref = self.get_max_ref();

        // Ensure cache arrays are allocated
        self.cache.ensure_allocated(mref, nat);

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
        self.get_coordination_number_with_derivatives(structure, &lattr)?;

        // Get lattice points for dispersion matrix
        let lattr_disp =
            crate::cutoff::get_lattice_points_cutoff(&periodic, lat_arr.view(), self.cutoff.disp2)?;

        // Calculate dispersion matrix
        if let Some(ref mut dispmat) = self.cache.dispmat {
            get_dispersion_matrix(
                structure,
                &self.model,
                &self.param,
                &lattr_disp,
                self.cutoff.disp2,
                dispmat,
            );
        }

        Ok(())
    }

    /// Calculate coordination numbers with derivatives
    ///
    /// Reference: tblite/disp/d4.f90::update (CN calculation part)
    fn get_coordination_number_with_derivatives(
        &mut self,
        structure: &Structure,
        trans: &ndarray::Array2<Real>,
    ) -> Result<()> {
        let nat = structure.natoms;

        if nat == 0 {
            return Ok(());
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

        let mut rcov = vec![0.0; max_atomic_number + 1];
        let mut en = vec![0.0; max_atomic_number + 1];

        for element in structure.elements.iter() {
            let atomic_num = element.atomic_number() as usize;
            rcov[atomic_num] = mctc::data::covalent_radius(atomic_num);
            en[atomic_num] = mctc::data::electronegativity(atomic_num);
        }

        let mut cn = ndarray::Array1::zeros(nat);
        let mut dcndr = ndarray::Array3::zeros((3, nat, nat));
        let mut dcndL = ndarray::Array3::zeros((3, 3, nat));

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
            Some(&mut dcndL),
        );

        self.cache.cn = cn.to_vec();
        self.cache.dcndr = dcndr;
        self.cache.dcndL = dcndL;

        Ok(())
    }

    /// Get maximum reference count
    fn get_max_ref(&self) -> usize {
        self.model.get_max_ref()
    }

    /// Get element indices for a structure
    fn get_element_indices(&self, structure: &Structure) -> (Vec<u8>, Vec<usize>) {
        let unique_elements: std::collections::HashSet<_> = structure
            .elements
            .iter()
            .map(|e| e.atomic_number())
            .collect();
        let mut unique_vec: Vec<_> = unique_elements.into_iter().collect();
        unique_vec.sort();

        let element_indices: Vec<usize> = structure
            .elements
            .iter()
            .map(|e| {
                unique_vec
                    .iter()
                    .position(|&x| x == e.atomic_number())
                    .unwrap_or(0)
            })
            .collect();

        (unique_vec, element_indices)
    }

    /// Calculate gradient from dispersion2 pairwise interactions
    ///
    /// Reference: tblite/disp/d4.f90::get_dispersion2
    fn get_dispersion2_gradient(&self, structure: &Structure) -> Result<Array2<Real>> {
        let nat = structure.natoms;
        let mut gradient = Array2::zeros((nat, 3));

        if nat < 2 {
            return Ok(gradient);
        }

        let mref = self.get_max_ref();

        // Get element indices
        let (unique_vec, element_indices) = self.get_element_indices(structure);
        let nid = unique_vec.len();

        // Allocate gwvec
        let mut gwvec = Array2::zeros((mref, nat));

        // Call weight_references
        self.model.weight_references(
            structure,
            &self.cache.cn,
            &vec![0.0; nat],
            &mut gwvec,
            None,
            None,
        );

        // Get C6 coefficients
        let mut c6 = ndarray::Array2::zeros((nat, nat));
        self.model
            .get_atomic_c6(structure, &gwvec, None, None, &mut c6, None, None);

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

        // Calculate pairwise gradients
        for iat in 0..nat {
            let izp = element_indices[iat];
            if izp >= nid {
                continue;
            }

            for jat in 0..iat {
                let jzp = element_indices[jat];
                if jzp >= nid {
                    continue;
                }

                // Get r4r2 for this pair
                let rrij = 3.0 * self.model.r4r2[izp] * self.model.r4r2[jzp];
                let r0ij = self.param.a1 * rrij.sqrt() + self.param.a2;
                let c6_ij = c6[[iat, jat]];

                for jtr in 0..n_trans {
                    let pos_i = structure.positions[iat];
                    let pos_j = structure.positions[jat];
                    let vec_x = pos_i.x - (pos_j.x + lattr[[0, jtr]]);
                    let vec_y = pos_i.y - (pos_j.y + lattr[[1, jtr]]);
                    let vec_z = pos_i.z - (pos_j.z + lattr[[2, jtr]]);

                    let r2 = vec_x * vec_x + vec_y * vec_y + vec_z * vec_z;
                    if r2 > cutoff2 || r2 < 1e-30 {
                        continue;
                    }

                    let r = r2.sqrt();
                    let r6 = r.powi(6);
                    let r8 = r.powi(8);
                    let r06 = r0ij.powi(6);
                    let r08 = r0ij.powi(8);

                    let t6 = 1.0 / (r6 + r06);
                    let t8 = 1.0 / (r8 + r08);

                    // Derivatives of damping functions
                    let dt6dr = -6.0 * r.powi(5) * t6 * t6;
                    let dt8dr = -8.0 * r.powi(7) * t8 * t8;

                    // Energy derivatives
                    let dedr =
                        -self.param.s6 * c6_ij * dt6dr - self.param.s8 * c6_ij * rrij * dt8dr;

                    // Chain rule to get gradient components
                    let inv_r = 1.0 / r;
                    let dedx = dedr * vec_x * inv_r;
                    let dedy = dedr * vec_y * inv_r;
                    let dedz = dedr * vec_z * inv_r;

                    // Add to gradient: iat gets +dedr, jat gets -dedr
                    gradient[[iat, 0]] += dedx;
                    gradient[[iat, 1]] += dedy;
                    gradient[[iat, 2]] += dedz;
                    gradient[[jat, 0]] -= dedx;
                    gradient[[jat, 1]] -= dedy;
                    gradient[[jat, 2]] -= dedz;
                }
            }
        }

        Ok(gradient)
    }
}

//============================================================================
// Standalone Functions (Direct Fortran Translation)
//============================================================================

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
    disp: &D4Model,
    param: &RationalDampingParameters,
    trans: &ndarray::Array2<Real>,
    cutoff: Real,
    dispmat: &mut ndarray::Array4<Real>,
) {
    let nat = mol.natoms;
    let cutoff2 = cutoff * cutoff;

    dispmat.fill(0.0);

    let (_, element_indices) = {
        let unique_elements: std::collections::HashSet<_> =
            mol.elements.iter().map(|e| e.atomic_number()).collect();
        let unique_vec: Vec<_> = unique_elements.into_iter().collect();
        let element_indices: Vec<usize> = mol
            .elements
            .iter()
            .map(|e| {
                unique_vec
                    .iter()
                    .position(|&x| x == e.atomic_number())
                    .unwrap_or(0)
            })
            .collect();
        (unique_vec, element_indices)
    };

    // Fortran: do iat = 1, mol%nat
    for iat in 0..nat {
        let izp = element_indices[iat];

        // Fortran: do jat = 1, iat
        for jat in 0..=iat {
            let jzp = element_indices[jat];

            // Fortran: rrij = 3*r4r2(izp)*r4r2(jzp)
            let rrij = 3.0 * disp.r4r2[izp] * disp.r4r2[jzp];

            // Fortran: r0ij = param%a1 * sqrt(rrij) + param%a2
            let r0ij = param.a1 * rrij.sqrt() + param.a2;

            let mut dE = 0.0;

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
                if r2 > cutoff2 || r2 < 1e-30 {
                    continue;
                }

                // Fortran: t6 = 1.0_wp/(r2**3 + r0ij**6)
                let r = r2.sqrt();
                let t6 = 1.0 / (r.powi(6) + r0ij.powi(6));

                // Fortran: t8 = 1.0_wp/(r2**4 + r0ij**8)
                let t8 = 1.0 / (r.powi(8) + r0ij.powi(8));

                // Fortran: edisp = param%s6*t6 + param%s8*rrij*t8
                let edisp = param.s6 * t6 + param.s8 * rrij * t8;

                // Fortran: dE = dE - edisp
                dE -= edisp;
            }

            // Fortran: do iref = 1, disp%ref(izp)
            let nref_i = disp.get_ref_count(izp);
            let nref_j = disp.get_ref_count(jzp);
            let mref = dispmat.shape()[0];

            for iref in 0..nref_i.min(mref) {
                for jref in 0..nref_j.min(mref) {
                    // Fortran: dispmat(iref, iat, jref, jat) = dE * disp%c6(iref, jref, izp, jzp)
                    let c6_ref = disp.get_c6_ref(izp, jzp, iref, jref);
                    dispmat[[iref, iat, jref, jat]] = dE * c6_ref;

                    // Fortran: dispmat(jref, jat, iref, iat) = dE * disp%c6(jref, iref, jzp, izp)
                    if iat != jat {
                        let c6_ref_sym = disp.get_c6_ref(jzp, izp, jref, iref);
                        dispmat[[jref, jat, iref, iat]] = dE * c6_ref_sym;
                    }
                }
            }
        }
    }
}

//============================================================================
// DispersionType Trait Implementation
//============================================================================

impl DispersionType for D4Dispersion {
    /// Evaluate selfconsistent energy of the dispersion correction
    ///
    /// Reference: tblite/disp/d4.f90::get_energy
    fn get_energy(
        &self,
        _ctx: &Context,
        structure: &Structure,
        wavefunction: &Wavefunction,
    ) -> Result<Real> {
        let nat = structure.natoms;
        if nat < 2 {
            return Ok(0.0);
        }

        let mref = self.get_max_ref();

        // Get charges from wavefunction
        let q = if let Some(qat) = wavefunction.qat.first() {
            if qat.len() == nat {
                qat.to_vec()
            } else {
                vec![0.0; nat]
            }
        } else {
            vec![0.0; nat]
        };

        // Allocate gwvec
        let mut gwvec = Array2::zeros((mref, nat));

        // Call weight_references
        self.model
            .weight_references(structure, &self.cache.cn, &q, &mut gwvec, None, None);

        // First try self-consistent calculation if cache is available
        if let Some(ref dispmat) = self.cache.dispmat {
            // Calculate energy: E = 0.5 * gwvec^T * dispmat * gwvec
            let mut energy = 0.0;
            for iref in 0..mref {
                for iat in 0..nat {
                    let gw_i = gwvec[[iref, iat]];
                    if gw_i.abs() < 1e-30 {
                        continue;
                    }

                    for jref in 0..mref {
                        for jat in 0..nat {
                            let gw_j = gwvec[[jref, jat]];
                            let dm = dispmat[[iref, iat, jref, jat]];
                            energy += 0.5 * gw_i * dm * gw_j;
                        }
                    }
                }
            }

            // Return self-consistent energy
            return Ok(energy);
        }

        // Fallback to standard calculation
        self.compute_dispersion(structure)
    }

    /// Evaluate gradient contributions from the selfconsistent dispersion correction
    ///
    /// Reference: tblite/disp/d4.f90::get_gradient
    fn get_gradient(
        &self,
        _ctx: &Context,
        structure: &Structure,
        wavefunction: &Wavefunction,
    ) -> Result<Array2<Real>> {
        let nat = structure.natoms;
        let mut gradient = Array2::zeros((nat, 3));

        if nat < 2 {
            return Ok(gradient);
        }

        let mref = self.get_max_ref();

        // Get charges from wavefunction
        let q = if let Some(qat) = wavefunction.qat.first() {
            if qat.len() == nat {
                qat.to_vec()
            } else {
                vec![0.0; nat]
            }
        } else {
            vec![0.0; nat]
        };

        // Allocate arrays
        let mut gwvec = Array2::zeros((mref, nat));
        let mut gwdcn = Array2::zeros((mref, nat));
        let mut dgwdq = Array2::zeros((mref, nat));
        let mut vvec = Array2::zeros((mref, nat));

        // Call weight_references with derivatives
        self.model.weight_references(
            structure,
            &self.cache.cn,
            &q,
            &mut gwvec,
            Some(&mut gwdcn),
            Some(&mut dgwdq),
        );

        // Try self-consistent gradient if cache is available
        if let Some(ref dispmat) = self.cache.dispmat {
            // Calculate vvec = dispmat * gwvec
            vvec.fill(0.0);
            for iref in 0..mref {
                for iat in 0..nat {
                    for jref in 0..mref {
                        for jat in 0..nat {
                            vvec[[iref, iat]] +=
                                dispmat[[iref, iat, jref, jat]] * gwvec[[jref, jat]];
                        }
                    }
                }
            }

            // Calculate dE/dCN = sum_ij vvec[i] * gwdcn[i] + vvec[j] * gwdcn[j]
            let mut dedcn = vec![0.0; nat];
            for iat in 0..nat {
                for iref in 0..mref {
                    dedcn[iat] += vvec[[iref, iat]] * gwdcn[[iref, iat]];
                }
            }

            // Add CN derivative chain: dE/dr = sum_ij dedcn[i] * dcndr[i,j]
            for iat in 0..nat {
                for jat in 0..nat {
                    for cart in 0..3 {
                        gradient[[iat, cart]] += dedcn[jat] * self.cache.dcndr[[cart, iat, jat]];
                    }
                }
            }

            // Also add direct pair gradient from dispersion2
            let pair_gradient = self.get_dispersion2_gradient(structure)?;
            for iat in 0..nat {
                for cart in 0..3 {
                    gradient[[iat, cart]] += pair_gradient[[iat, cart]];
                }
            }

            return Ok(gradient);
        }

        // Fallback to standard dispersion gradient
        self.get_dispersion2_gradient(structure)
    }

    /// Evaluate charge dependent potential shift from the dispersion correction
    ///
    /// Reference: tblite/disp/d4.f90::get_potential
    fn get_potential(
        &self,
        _ctx: &Context,
        structure: &Structure,
        wavefunction: &Wavefunction,
    ) -> Result<Array1<Real>> {
        let nat = structure.natoms;
        let mut potential = Array1::zeros(nat);

        if nat < 2 {
            return Ok(potential);
        }

        let mref = self.get_max_ref();

        // Get charges from wavefunction
        let q = if let Some(qat) = wavefunction.qat.first() {
            if qat.len() == nat {
                qat.to_vec()
            } else {
                vec![0.0; nat]
            }
        } else {
            vec![0.0; nat]
        };

        // Try self-consistent potential if cache is available
        if let Some(ref dispmat) = self.cache.dispmat {
            // Allocate arrays
            let mut gwvec = Array2::zeros((mref, nat));
            let mut gwdcn = Array2::zeros((mref, nat));
            let mut dgwdq = Array2::zeros((mref, nat));
            let mut vvec = Array2::zeros((mref, nat));

            // Call weight_references with derivatives
            self.model.weight_references(
                structure,
                &self.cache.cn,
                &q,
                &mut gwvec,
                Some(&mut gwdcn),
                Some(&mut dgwdq),
            );

            // Calculate vvec = dispmat * gwvec
            vvec.fill(0.0);
            for iref in 0..mref {
                for iat in 0..nat {
                    for jref in 0..mref {
                        for jat in 0..nat {
                            vvec[[iref, iat]] +=
                                dispmat[[iref, iat, jref, jat]] * gwvec[[jref, jat]];
                        }
                    }
                }
            }

            // Calculate potential: vvec * dgwdq, summed over references
            for iat in 0..nat {
                for iref in 0..mref {
                    potential[iat] += vvec[[iref, iat]] * dgwdq[[iref, iat]];
                }
            }

            return Ok(potential);
        }

        // Fallback to zero potential
        Ok(potential)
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
        assert!((d4.param.s8 - 0.9499).abs() < 1e-10);
        assert!((d4.param.a1 - 0.9448).abs() < 1e-10);
        assert!((d4.param.a2 - 8.9700).abs() < 1e-10);
    }

    #[test]
    fn test_d4_cache_creation() {
        let elements = vec![Element::Hydrogen, Element::Hydrogen];
        let positions = vec![Point3::new(0.0, 0.0, 0.0), Point3::new(0.74, 0.0, 0.0)];
        let structure = Structure::new(elements, positions).unwrap();
        let d4 = D4Dispersion::from_gfn2(&structure);

        assert_eq!(d4.cache.cn.len(), 2);
        assert_eq!(d4.cache.dcndr.shape(), &[3, 2, 2]);
        assert_eq!(d4.cache.dcndL.shape(), &[3, 3, 2]);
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
}
