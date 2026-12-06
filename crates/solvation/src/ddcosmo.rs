//! Spatial-binned domain-decomposition COSMO (ddCOSMO) continuum solvation core.
//!
//! Solves the linear-scaling overlapping-sphere domain-decomposition C-PCM equations:
//! - Primal: `L X = b`, with `b_{i,lm} = -int_{S^2} u_i(s) Y_{lm}(s) phi_i(s) ds`
//! - Adjoint: `L^T S = Psi`, with `Psi` scaled by sphere radius `R_i` so `L` is dimensionless
//! - Energy: `E = keps * <Psi, X> = keps * <S, b>`
//!
//! Uses exact real spherical harmonics without net Condon-Shortley sign, C^2 quintic
//! overlap switching (`fsw`/`dfsw`), 3D spatial-binned sparse neighbor lists,
//! DIIS-accelerated Jacobi solves, analytic operator derivatives (`fdoka`/`fdokb`/`fdoga`),
//! and both iterative `O(N)` and bounded-dense symmetric response matrix (`G`) point-charge
//! evaluation.

use crate::lebedev::{LebedevGrid, LebedevOrder};
use crate::settings::{dielectric_serde, CavityRadii};
use crate::solvent::lookup_solvent;
use crate::{CdsSettings, ShiftSettings, SolvationError, SolvationResult};
use nalgebra::DMatrix;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::f64::consts::{PI, SQRT_2};

#[path = "ddcosmo_curvature.rs"]
mod curvature;

const FOUR_PI: f64 = 4.0 * PI;
const SQRT_4PI: f64 = 3.544_907_701_811_031_8;

/// `tblite` ALPB dielectric scaling parameter `alpha` used by `DdCosmoDielectric::TbliteScaled`.
pub const DDCOSMO_TBLITE_ALPHA: f64 = 0.571_412;

/// Default DIIS subspace size for Jacobi/DIIS ddCOSMO linear solves.
pub const DEFAULT_DDCOSMO_DIIS: usize = 25;

/// Default maximum iterations for ddCOSMO linear solves.
pub const DEFAULT_DDCOSMO_MAX_ITER: usize = 200;

/// Dielectric scaling convention for ddCOSMO.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum DdCosmoDielectric {
    /// Standard COSMO / PySCF conductor factor: `f(eps) = 1 - 1/eps`, `keps = 0.5 * f(eps)`.
    #[default]
    Standard,
    /// `tblite` C-PCM scaling: `f(eps) = (1 - 1/eps) / (1 + 0.571412)`, `keps = 0.5 * f(eps)`.
    TbliteScaled,
}

impl DdCosmoDielectric {
    /// Energy prefactor `keps` in `E = keps * <Psi, X>`.
    pub fn keps(self, dielectric: f64) -> f64 {
        let base = if dielectric.is_infinite() {
            0.5
        } else {
            0.5 * (1.0 - 1.0 / dielectric)
        };
        match self {
            Self::Standard => base,
            Self::TbliteScaled => base / (1.0 + DDCOSMO_TBLITE_ALPHA),
        }
    }

    /// Full dielectric scaling factor `f(eps) = 2 * keps`.
    pub fn factor(self, dielectric: f64) -> f64 {
        2.0 * self.keps(dielectric)
    }
}

/// Configuration for domain-decomposition COSMO (ddCOSMO) continuum solvation.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DdCosmoSettings {
    /// Static relative permittivity (`>= 1.0`, or `f64::INFINITY` / `"conductor"`).
    #[serde(with = "dielectric_serde")]
    pub dielectric: f64,
    /// Dielectric scaling convention (`Standard` for PySCF/DFT, `TbliteScaled` for tblite parity).
    #[serde(default)]
    pub dielectric_scaling: DdCosmoDielectric,
    /// Maximum spherical-harmonic angular momentum `lmax` (default `6`, giving `49` basis functions).
    pub lmax: usize,
    /// Lebedev angular quadrature points per sphere (default `110`, PySCF `lebedev_order=17`).
    pub angular_points: usize,
    /// Regularization width `eta` of the C^2 overlap switch (default `0.1` PySCF; `2.0` tblite).
    pub eta: f64,
    /// Iterative Jacobi/DIIS H^{-1/2}-norm convergence threshold (default `1e-10`).
    pub tolerance: f64,
    /// Maximum Jacobi/DIIS iterations (default `200`).
    pub max_iter: usize,
    /// DIIS history subspace depth (`0` disables DIIS and runs plain Jacobi; default `25`).
    pub diis_max: usize,
    /// Atomic cavity radii specification in bohr (default PySCF `1.2 * modified Bondi`).
    #[serde(default)]
    pub radii: CavityRadii,
    /// Optional SASA-based CDS non-electrostatic term.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cds: Option<CdsSettings>,
    /// Optional solvent / standard-state reference free-energy shift.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shift: Option<ShiftSettings>,
}

impl DdCosmoSettings {
    /// Standard ddCOSMO settings (`lmax=6`, `110` Lebedev points, `eta=0.1`, `tol=1e-10`).
    pub fn new(dielectric: f64, radii: CavityRadii) -> SolvationResult<Self> {
        let settings = Self {
            dielectric,
            dielectric_scaling: DdCosmoDielectric::Standard,
            lmax: 6,
            angular_points: 110,
            eta: 0.1,
            tolerance: 1.0e-10,
            max_iter: DEFAULT_DDCOSMO_MAX_ITER,
            diis_max: DEFAULT_DDCOSMO_DIIS,
            radii,
            cds: None,
            shift: None,
        };
        settings.validate()?;
        Ok(settings)
    }

    /// Standard conductor-limit (`eps = inf`) ddCOSMO settings.
    pub fn conductor(radii: CavityRadii) -> SolvationResult<Self> {
        Self::new(f64::INFINITY, radii)
    }

    /// Standard ddCOSMO settings for a named solvent from the shared catalog.
    pub fn from_solvent(solvent: &str, radii: CavityRadii) -> SolvationResult<Self> {
        let data = lookup_solvent(solvent)?;
        Self::new(data.dielectric, radii)
    }

    /// `tblite`-compatible C-PCM ddCOSMO settings (`74` Lebedev points, `eta=2.0`,
    /// `TbliteScaled`, COSMO radii).
    pub fn tblite_solvent(solvent: &str) -> SolvationResult<Self> {
        let data = lookup_solvent(solvent)?;
        let settings = Self {
            dielectric: data.dielectric,
            dielectric_scaling: DdCosmoDielectric::TbliteScaled,
            lmax: 6,
            angular_points: 74,
            eta: 2.0,
            tolerance: 1.0e-8,
            max_iter: DEFAULT_DDCOSMO_MAX_ITER,
            diis_max: DEFAULT_DDCOSMO_DIIS,
            radii: CavityRadii::Cosmo {
                scale: 1.0,
                probe_bohr: 0.0,
            },
            cds: None,
            shift: None,
        };
        settings.validate()?;
        Ok(settings)
    }

    pub fn with_dielectric_scaling(mut self, scaling: DdCosmoDielectric) -> Self {
        self.dielectric_scaling = scaling;
        self
    }

    pub fn with_lmax(mut self, lmax: usize) -> SolvationResult<Self> {
        self.lmax = lmax;
        self.validate()?;
        Ok(self)
    }

    pub fn with_angular_points(mut self, angular_points: usize) -> SolvationResult<Self> {
        self.angular_points = angular_points;
        self.validate()?;
        Ok(self)
    }

    pub fn with_eta(mut self, eta: f64) -> SolvationResult<Self> {
        self.eta = eta;
        self.validate()?;
        Ok(self)
    }

    pub fn with_tolerance(mut self, tolerance: f64) -> SolvationResult<Self> {
        self.tolerance = tolerance;
        self.validate()?;
        Ok(self)
    }

    pub fn with_max_iter(mut self, max_iter: usize) -> SolvationResult<Self> {
        self.max_iter = max_iter;
        self.validate()?;
        Ok(self)
    }

    pub fn with_diis_max(mut self, diis_max: usize) -> Self {
        self.diis_max = diis_max;
        self
    }

    pub fn with_cds(mut self, cds: CdsSettings) -> SolvationResult<Self> {
        cds.validate()?;
        self.cds = Some(cds);
        Ok(self)
    }

    pub fn with_shift(mut self, shift: ShiftSettings) -> SolvationResult<Self> {
        shift.validate()?;
        self.shift = Some(shift);
        Ok(self)
    }

    pub fn keps(&self) -> f64 {
        self.dielectric_scaling.keps(self.dielectric)
    }

    pub fn scf_label(&self) -> &'static str {
        "self-consistent ddCOSMO"
    }

    pub fn fixed_charge_label(&self) -> &'static str {
        "fixed-charge ddCOSMO"
    }

    pub fn validate(&self) -> SolvationResult<()> {
        if self.dielectric.is_nan() || self.dielectric < 1.0 {
            return Err(SolvationError::InvalidInput(
                "ddCOSMO dielectric must be >= 1.0 or positive infinity".into(),
            ));
        }
        if self.lmax > 20 {
            return Err(SolvationError::InvalidInput(format!(
                "ddCOSMO lmax={} exceeds supported maximum 20",
                self.lmax
            )));
        }
        let _ = LebedevOrder::from_points(self.angular_points)?;
        if !self.eta.is_finite() || self.eta <= 0.0 {
            return Err(SolvationError::InvalidInput(
                "ddCOSMO regularization eta must be finite and positive".into(),
            ));
        }
        if !self.tolerance.is_finite() || self.tolerance <= 0.0 {
            return Err(SolvationError::InvalidInput(
                "ddCOSMO convergence tolerance must be finite and positive".into(),
            ));
        }
        if self.max_iter == 0 {
            return Err(SolvationError::InvalidInput(
                "ddCOSMO max_iter must be positive".into(),
            ));
        }
        self.radii.validate()?;
        if let Some(cds) = &self.cds {
            cds.validate()?;
        }
        if let Some(shift) = &self.shift {
            shift.validate()?;
        }
        Ok(())
    }

    /// Prepare geometry-dependent ddCOSMO operators at `positions_bohr` for `atomic_numbers`.
    pub fn prepare(
        &self,
        positions_bohr: &[[f64; 3]],
        atomic_numbers: &[u8],
    ) -> SolvationResult<PreparedDdCosmo> {
        self.validate()?;
        if positions_bohr.len() != atomic_numbers.len() {
            return Err(SolvationError::InvalidInput(
                "ddCOSMO positions and atomic numbers must have identical length".into(),
            ));
        }
        let radii = self.radii.resolve(atomic_numbers)?;
        let order = LebedevOrder::from_points(self.angular_points)?;
        let grid = LebedevGrid::new(order);
        let weights = grid.solid_angle_weights();
        PreparedDdCosmo::from_grid(
            positions_bohr,
            &radii,
            &grid.points,
            &weights,
            self.lmax,
            self.eta,
            self.keps(),
            self.tolerance,
            self.max_iter,
            self.diis_max,
        )
    }
}

/// Convergence diagnostics for an iterative ddCOSMO linear solve.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DdSolveInfo {
    pub iterations: usize,
    pub residual: f64,
    pub converged: bool,
}

/// Point-charge ddCOSMO solution bundle (energy, potentials, and multipole intermediates).
#[derive(Clone, Debug)]
pub struct DdPointSolution {
    pub energy: f64,
    pub atom_energies: Vec<f64>,
    pub potential: Vec<f64>,
    pub phi: Vec<f64>,
    pub sigma: Vec<f64>,
    pub adjoint: Vec<f64>,
    pub primal_info: DdSolveInfo,
    pub adjoint_info: DdSolveInfo,
}

/// Reusable scratch buffers for allocation-free ddCOSMO operator applications and solves.
#[derive(Clone, Debug)]
pub struct DdWorkspace {
    plm: Vec<f64>,
    vcos: Vec<f64>,
    vsin: Vec<f64>,
    basloc: Vec<f64>,
    dbsloc: Vec<[f64; 3]>,
    xi_grid: Vec<f64>,
    phi_grid: Vec<f64>,
}

impl DdWorkspace {
    pub fn new(nat: usize, ngrid: usize, lmax: usize) -> Self {
        let nylm = (lmax + 1) * (lmax + 1);
        Self {
            plm: vec![0.0; nylm],
            vcos: vec![0.0; lmax + 1],
            vsin: vec![0.0; lmax + 1],
            basloc: vec![0.0; nylm],
            dbsloc: vec![[0.0; 3]; nylm],
            xi_grid: vec![0.0; nat * ngrid],
            phi_grid: vec![0.0; nat * ngrid],
        }
    }
}

/// C^2 quintic ddCOSMO cavity switching function (`s = -1`, transition on `(1 - eta, 1)`).
///
/// Matches both `tblite` `fsw(t, -1.0, eta)` and PySCF `regularize_xt(t, eta)`.
#[inline]
pub fn fsw(t: f64, eta: f64) -> f64 {
    fsw_shifted(t, -1.0, eta)
}

/// First derivative `d(fsw)/dt` for `s = -1`.
///
/// Matches both `tblite` `dfsw(t, -1.0, eta)` and PySCF `regularize_xt1(t, eta)`.
#[inline]
pub fn dfsw(t: f64, eta: f64) -> f64 {
    dfsw_shifted(t, -1.0, eta)
}

/// Shifted fifth-degree ddCOSMO switching function `fsw(t, s, eta)`.
#[inline]
pub fn fsw_shifted(t: f64, s: f64, eta: f64) -> f64 {
    let x = t - 0.5 * (s + 1.0) * eta;
    let flow = 1.0 - eta;
    if x >= 1.0 {
        0.0
    } else if x <= flow {
        1.0
    } else {
        let omx = 1.0 - x;
        let a = 15.0 * eta - 12.0;
        let b = 10.0 * eta * eta - 15.0 * eta + 6.0;
        let inv_eta5 = 1.0 / (eta * eta * eta * eta * eta);
        (omx * omx * omx) * (6.0 * x * x + a * x + b) * inv_eta5
    }
}

/// First derivative of the shifted fifth-degree switching function `dfsw(t, s, eta)`.
#[inline]
pub fn dfsw_shifted(t: f64, s: f64, eta: f64) -> f64 {
    let x = t - 0.5 * (s + 1.0) * eta;
    let flow = 1.0 - eta;
    if x >= 1.0 || x <= flow {
        0.0
    } else {
        let omx = 1.0 - x;
        let shifted = x - 1.0 + eta;
        let inv_eta5 = 1.0 / (eta * eta * eta * eta * eta);
        -30.0 * (omx * omx) * (shifted * shifted) * inv_eta5
    }
}

/// Geometry-prepared spatial-binned ddCOSMO domain-decomposition operator.
///
/// Multipolar vectors have flat length `nat * nylm`, contiguous per atom:
/// sphere `iat` occupies `vec[iat * nylm .. (iat + 1) * nylm]`.
#[derive(Clone, Debug)]
pub struct PreparedDdCosmo {
    lmax: usize,
    nylm: usize,
    nat: usize,
    ngrid: usize,
    ncav: usize,
    eta: f64,
    keps: f64,
    tolerance: f64,
    max_iter: usize,
    diis_max: usize,
    positions: Vec<[f64; 3]>,
    radii: Vec<f64>,
    grid: Vec<[f64; 3]>,
    w: Vec<f64>,
    basis: Vec<f64>,
    fact: Vec<f64>,
    facl: Vec<f64>,
    facs: Vec<f64>,
    inl: Vec<usize>,
    nl: Vec<usize>,
    fi: Vec<f64>,
    ui: Vec<f64>,
    zi: Vec<[f64; 3]>,
    ccav: Vec<[f64; 3]>,
    cavity_owners: Vec<(usize, usize)>,
}

impl PreparedDdCosmo {
    /// Construct a `PreparedDdCosmo` from explicit sphere centers, radii (bohr), unit-sphere
    /// quadrature directions, and solid-angle weights summing to `4π`.
    #[allow(clippy::too_many_arguments)]
    pub fn from_grid(
        positions: &[[f64; 3]],
        radii: &[f64],
        grid_points: &[[f64; 3]],
        solid_angle_weights: &[f64],
        lmax: usize,
        eta: f64,
        keps: f64,
        tolerance: f64,
        max_iter: usize,
        diis_max: usize,
    ) -> SolvationResult<Self> {
        let nat = positions.len();
        let ngrid = grid_points.len();
        if nat == 0 || radii.len() != nat {
            return Err(SolvationError::InvalidInput(
                "ddCOSMO requires nonempty matching positions and radii".into(),
            ));
        }
        if ngrid == 0 || solid_angle_weights.len() != ngrid {
            return Err(SolvationError::InvalidInput(
                "ddCOSMO requires nonempty matching angular grid points and weights".into(),
            ));
        }
        if positions.iter().flatten().any(|v| !v.is_finite())
            || radii.iter().any(|&r| !r.is_finite() || r <= 0.0)
        {
            return Err(SolvationError::InvalidInput(
                "ddCOSMO positions must be finite and radii positive finite".into(),
            ));
        }
        if !eta.is_finite() || eta <= 0.0 || !keps.is_finite() {
            return Err(SolvationError::InvalidInput(
                "ddCOSMO eta must be positive finite and keps finite".into(),
            ));
        }
        if !tolerance.is_finite() || tolerance <= 0.0 || max_iter == 0 {
            return Err(SolvationError::InvalidInput(
                "ddCOSMO tolerance must be positive finite and max_iter positive".into(),
            ));
        }

        let nylm = (lmax + 1) * (lmax + 1);
        let fact_len = (2 * lmax + 1).max(2);
        let mut fact = vec![0.0; fact_len];
        fact[0] = 1.0;
        fact[1] = 1.0;
        for i in 2..fact_len {
            fact[i] = i as f64 * fact[i - 1];
        }

        let mut facl = vec![0.0; lmax + 1];
        let mut facs = vec![0.0; nylm];
        for l in 0..=lmax {
            let ind = l * l + l;
            let fl = (2.0 * l as f64 + 1.0) / FOUR_PI;
            let ffl = fl.sqrt();
            facl[l] = fl;
            facs[ind] = ffl;
            for m in 1..=l {
                let mut fnorm = SQRT_2 * ffl * (fact[l - m] / fact[l + m]).sqrt();
                if m % 2 == 1 {
                    fnorm = -fnorm;
                }
                facs[ind + m] = fnorm;
                facs[ind - m] = fnorm;
            }
        }

        let mut basis = vec![0.0; ngrid * nylm];
        let mut plm = vec![0.0; nylm];
        let mut vcos = vec![0.0; lmax + 1];
        let mut vsin = vec![0.0; lmax + 1];
        for (ig, dir) in grid_points.iter().enumerate() {
            eval_ylmbas(
                lmax,
                &facs,
                dir,
                &mut basis[ig * nylm..(ig + 1) * nylm],
                &mut plm,
                &mut vcos,
                &mut vsin,
            );
        }

        let (inl, nl) = build_spatial_overlap_neighbors(positions, radii);

        let mut fi = vec![0.0; nat * ngrid];
        let mut ui = vec![0.0; nat * ngrid];
        let mut zi = vec![[0.0; 3]; nat * ngrid];
        let tlow = 1.0 - eta;
        for iat in 0..nat {
            let ri = radii[iat];
            let pi = positions[iat];
            let row = iat * ngrid;
            for ig in 0..ngrid {
                let g = grid_points[ig];
                let px = pi[0] + ri * g[0];
                let py = pi[1] + ri * g[1];
                let pz = pi[2] + ri * g[2];
                let mut fi_val = 0.0;
                let mut zi_val = [0.0; 3];
                for &jat in &nl[inl[iat]..inl[iat + 1]] {
                    let pj = positions[jat];
                    let vx = px - pj[0];
                    let vy = py - pj[1];
                    let vz = pz - pj[2];
                    let vv = (vx * vx + vy * vy + vz * vz).sqrt();
                    let inv_rj = 1.0 / radii[jat];
                    let t = vv * inv_rj;
                    let xt = fsw(t, eta);
                    if t < 1.0 && t > tlow && vv > 1.0e-14 {
                        let fac = dfsw(t, eta) * inv_rj / vv;
                        zi_val[0] += fac * vx;
                        zi_val[1] += fac * vy;
                        zi_val[2] += fac * vz;
                    }
                    fi_val += xt;
                }
                fi[row + ig] = fi_val;
                zi[row + ig] = zi_val;
                if fi_val <= 1.0 {
                    ui[row + ig] = 1.0 - fi_val;
                }
            }
        }

        let mut ccav = Vec::new();
        let mut cavity_owners = Vec::new();
        for iat in 0..nat {
            let ri = radii[iat];
            let pi = positions[iat];
            let row = iat * ngrid;
            for ig in 0..ngrid {
                if ui[row + ig] > 0.0 {
                    let g = grid_points[ig];
                    ccav.push([pi[0] + ri * g[0], pi[1] + ri * g[1], pi[2] + ri * g[2]]);
                    cavity_owners.push((iat, ig));
                }
            }
        }
        let ncav = ccav.len();

        Ok(Self {
            lmax,
            nylm,
            nat,
            ngrid,
            ncav,
            eta,
            keps,
            tolerance,
            max_iter,
            diis_max,
            positions: positions.to_vec(),
            radii: radii.to_vec(),
            grid: grid_points.to_vec(),
            w: solid_angle_weights.to_vec(),
            basis,
            fact,
            facl,
            facs,
            inl,
            nl,
            fi,
            ui,
            zi,
            ccav,
            cavity_owners,
        })
    }

    pub fn workspace(&self) -> DdWorkspace {
        DdWorkspace::new(self.nat, self.ngrid, self.lmax)
    }

    pub fn natoms(&self) -> usize {
        self.nat
    }

    pub fn lmax(&self) -> usize {
        self.lmax
    }

    pub fn nylm(&self) -> usize {
        self.nylm
    }

    pub fn ngrid(&self) -> usize {
        self.ngrid
    }

    pub fn ncav(&self) -> usize {
        self.ncav
    }

    pub fn eta(&self) -> f64 {
        self.eta
    }

    pub fn keps(&self) -> f64 {
        self.keps
    }

    pub fn tolerance(&self) -> f64 {
        self.tolerance
    }

    pub fn max_iter(&self) -> usize {
        self.max_iter
    }

    pub fn diis_max(&self) -> usize {
        self.diis_max
    }

    pub fn positions(&self) -> &[[f64; 3]] {
        &self.positions
    }

    pub fn radii(&self) -> &[f64] {
        &self.radii
    }

    pub fn grid_points(&self) -> &[[f64; 3]] {
        &self.grid
    }

    /// Solid-angle quadrature weights (summing to `4π`).
    pub fn weights(&self) -> &[f64] {
        &self.w
    }

    /// Precomputed real spherical harmonics on the unit sphere, layout `[ig * nylm + ilm]`.
    pub fn basis(&self) -> &[f64] {
        &self.basis
    }

    /// Factorials `0..=max(2*lmax, 1)`.
    pub fn fact(&self) -> &[f64] {
        &self.fact
    }

    /// Per-angular-momentum factor `(2l + 1) / (4π)` of length `lmax + 1`.
    pub fn facl_by_l(&self) -> &[f64] {
        &self.facl
    }

    /// Real spherical harmonic normalization prefactors of length `nylm`.
    pub fn facs(&self) -> &[f64] {
        &self.facs
    }

    /// CSR offsets into `neighbor_indices()` of length `nat + 1`.
    pub fn neighbor_offsets(&self) -> &[usize] {
        &self.inl
    }

    /// CSR neighbor atom indices (`dist <= r_i + r_j`).
    pub fn neighbor_indices(&self) -> &[usize] {
        &self.nl
    }

    /// Overlap sums `fi`, layout `[iat * ngrid + ig]`.
    pub fn fi(&self) -> &[f64] {
        &self.fi
    }

    /// Exposed cavity weights `ui = max(1 - fi, 0)`, layout `[iat * ngrid + ig]`.
    pub fn ui(&self) -> &[f64] {
        &self.ui
    }

    /// Overlap gradients `zi = d(fi)/d(r_i)`, layout `[iat * ngrid + ig]`.
    pub fn zi(&self) -> &[[f64; 3]] {
        &self.zi
    }

    /// Exposed cavity point coordinates in bohr, length `ncav`.
    pub fn cavity_points(&self) -> &[[f64; 3]] {
        &self.ccav
    }

    /// `(atom_index, grid_index)` owner for each exposed cavity point, length `ncav`.
    pub fn cavity_owners(&self) -> &[(usize, usize)] {
        &self.cavity_owners
    }

    /// Evaluate the real orthonormal spherical harmonics `Y_{lm}(dir)` (`|dir| == 1`) using
    /// the exact same ordering and phase convention as this ddCOSMO operator.
    pub fn eval_real_sph(
        &self,
        dir: &[f64; 3],
        out: &mut [f64],
        plm: &mut [f64],
        vcos: &mut [f64],
        vsin: &mut [f64],
    ) {
        eval_ylmbas(self.lmax, &self.facs, dir, out, plm, vcos, vsin);
    }

    /// Evaluate real spherical harmonics and their Cartesian surface gradients `dY_{lm}/d(dir)`.
    pub fn eval_real_sph_deriv(
        &self,
        dir: &[f64; 3],
        out_val: &mut [f64],
        out_grad: &mut [[f64; 3]],
        plm: &mut [f64],
        vcos: &mut [f64],
        vsin: &mut [f64],
    ) {
        eval_dbasis(
            self.lmax, &self.facs, dir, out_val, out_grad, plm, vcos, vsin,
        );
    }

    /// Exposed atomic cavity surface areas `R_i^2 * sum_g w_g u_{i,g}` in bohr².
    pub fn surface_areas(&self) -> Vec<f64> {
        let mut areas = vec![0.0; self.nat];
        for iat in 0..self.nat {
            let r2 = self.radii[iat] * self.radii[iat];
            let row = iat * self.ngrid;
            let mut sum = 0.0;
            for ig in 0..self.ngrid {
                sum += self.w[ig] * self.ui[row + ig];
            }
            areas[iat] = r2 * sum;
        }
        areas
    }

    /// Integrate a grid vector `values` of length `ngrid` against `Y_{lm}` into `out` (`nylm`).
    pub fn intrhs_into(&self, values: &[f64], out: &mut [f64]) -> SolvationResult<()> {
        if values.len() != self.ngrid || out.len() != self.nylm {
            return Err(SolvationError::InvalidInput(
                "ddCOSMO intrhs buffer length mismatch".into(),
            ));
        }
        out.fill(0.0);
        for ig in 0..self.ngrid {
            let weight = self.w[ig] * values[ig];
            if weight == 0.0 {
                continue;
            }
            let bas = &self.basis[ig * self.nylm..(ig + 1) * self.nylm];
            for ilm in 0..self.nylm {
                out[ilm] += bas[ilm] * weight;
            }
        }
        Ok(())
    }

    /// Project exposed-cavity potentials `phi_cav` (length `ncav`) onto the primal RHS
    /// `b_{i,lm} = -sum_{g} w_g u_{i,g} Y_{lm}(s_g) phi_{i,g}` (length `nat * nylm`).
    pub fn project_potential(&self, phi_cav: &[f64]) -> SolvationResult<Vec<f64>> {
        if phi_cav.len() != self.ncav {
            return Err(SolvationError::InvalidInput(format!(
                "ddCOSMO cavity potential length {} does not match ncav {}",
                phi_cav.len(),
                self.ncav
            )));
        }
        let mut rhs = vec![0.0; self.nat * self.nylm];
        for (ic, &(iat, ig)) in self.cavity_owners.iter().enumerate() {
            let weight = -self.w[ig] * self.ui[iat * self.ngrid + ig] * phi_cav[ic];
            let bas = &self.basis[ig * self.nylm..(ig + 1) * self.nylm];
            let dst = &mut rhs[iat * self.nylm..(iat + 1) * self.nylm];
            for ilm in 0..self.nylm {
                dst[ilm] += bas[ilm] * weight;
            }
        }
        Ok(rhs)
    }

    /// Apply the inverse diagonal block `D^{-1} x` (`x_{i,lm} *= (2l + 1) / (4π)`).
    pub fn apply_diagonal_inverse(&self, x: &[f64], out: &mut [f64]) -> SolvationResult<()> {
        let ndof = self.nat * self.nylm;
        if x.len() != ndof || out.len() != ndof {
            return Err(SolvationError::InvalidInput(
                "ddCOSMO diagonal inverse vector length mismatch".into(),
            ));
        }
        for iat in 0..self.nat {
            let base = iat * self.nylm;
            for l in 0..=self.lmax {
                let fl = self.facl[l];
                let start = base + l * l;
                let end = start + (2 * l + 1);
                for idx in start..end {
                    out[idx] = x[idx] * fl;
                }
            }
        }
        Ok(())
    }

    /// Evaluate the multipolar interaction sum `sum_{l,m} (t^l * 4π/(2l+1)) * Y_{lm} * sigma_{lm}`.
    #[inline]
    pub fn intmlp(&self, t: f64, sigma_atom: &[f64], basloc: &[f64]) -> f64 {
        let mut tt = 1.0;
        let mut ss = 0.0;
        for l in 0..=self.lmax {
            let fac = tt / self.facl[l];
            let start = l * l;
            let end = start + (2 * l + 1);
            let mut lsum = 0.0;
            for idx in start..end {
                lsum += basloc[idx] * sigma_atom[idx];
            }
            ss += fac * lsum;
            tt *= t;
        }
        ss
    }

    /// Off-diagonal COSMO potential on sphere `iat` due to overlapping neighbors.
    pub fn calcv_into(
        &self,
        iat: usize,
        sigma: &[f64],
        pot: &mut [f64],
        ws: &mut DdWorkspace,
    ) -> SolvationResult<()> {
        if iat >= self.nat || sigma.len() != self.nat * self.nylm || pot.len() != self.ngrid {
            return Err(SolvationError::InvalidInput(
                "ddCOSMO calcv argument dimension mismatch".into(),
            ));
        }
        pot.fill(0.0);
        let ri = self.radii[iat];
        let pi = self.positions[iat];
        let row = iat * self.ngrid;
        let neighbors = &self.nl[self.inl[iat]..self.inl[iat + 1]];
        if neighbors.is_empty() {
            return Ok(());
        }
        for its in 0..self.ngrid {
            if self.ui[row + its] >= 1.0 {
                continue;
            }
            let g = self.grid[its];
            let px = pi[0] + ri * g[0];
            let py = pi[1] + ri * g[1];
            let pz = pi[2] + ri * g[2];
            let fi_val = self.fi[row + its];
            let inv_fi = if fi_val > 1.0 { 1.0 / fi_val } else { 1.0 };
            let mut acc = 0.0;
            for &jat in neighbors {
                let pj = self.positions[jat];
                let vx = px - pj[0];
                let vy = py - pj[1];
                let vz = pz - pj[2];
                let vv = (vx * vx + vy * vy + vz * vz).sqrt();
                if vv <= 1.0e-14 {
                    continue;
                }
                let tij = vv / self.radii[jat];
                if tij >= 1.0 {
                    continue;
                }
                let inv_vv = 1.0 / vv;
                let sij = [vx * inv_vv, vy * inv_vv, vz * inv_vv];
                let oij = fsw(tij, self.eta) * inv_fi;
                eval_ylmbas(
                    self.lmax,
                    &self.facs,
                    &sij,
                    &mut ws.basloc,
                    &mut ws.plm,
                    &mut ws.vcos,
                    &mut ws.vsin,
                );
                let sig_j = &sigma[jat * self.nylm..(jat + 1) * self.nylm];
                acc += oij * self.intmlp(tij, sig_j, &ws.basloc);
            }
            pot[its] = acc;
        }
        Ok(())
    }

    /// Apply the negative off-diagonal primal operator `L_off x` (so `L x = D x + lx(x)`).
    pub fn apply_lx(
        &self,
        x: &[f64],
        out: &mut [f64],
        ws: &mut DdWorkspace,
    ) -> SolvationResult<()> {
        let ndof = self.nat * self.nylm;
        if x.len() != ndof || out.len() != ndof {
            return Err(SolvationError::InvalidInput(
                "ddCOSMO lx vector length mismatch".into(),
            ));
        }
        for iat in 0..self.nat {
            let ri = self.radii[iat];
            let pi = self.positions[iat];
            let row = iat * self.ngrid;
            let dst = &mut out[iat * self.nylm..(iat + 1) * self.nylm];
            dst.fill(0.0);
            let neighbors = &self.nl[self.inl[iat]..self.inl[iat + 1]];
            if neighbors.is_empty() {
                continue;
            }
            for its in 0..self.ngrid {
                if self.ui[row + its] >= 1.0 {
                    continue;
                }
                let g = self.grid[its];
                let px = pi[0] + ri * g[0];
                let py = pi[1] + ri * g[1];
                let pz = pi[2] + ri * g[2];
                let fi_val = self.fi[row + its];
                let inv_fi = if fi_val > 1.0 { 1.0 / fi_val } else { 1.0 };
                let mut acc = 0.0;
                for &jat in neighbors {
                    let pj = self.positions[jat];
                    let vx = px - pj[0];
                    let vy = py - pj[1];
                    let vz = pz - pj[2];
                    let vv = (vx * vx + vy * vy + vz * vz).sqrt();
                    if vv <= 1.0e-14 {
                        continue;
                    }
                    let tij = vv / self.radii[jat];
                    if tij >= 1.0 {
                        continue;
                    }
                    let inv_vv = 1.0 / vv;
                    let sij = [vx * inv_vv, vy * inv_vv, vz * inv_vv];
                    let oij = fsw(tij, self.eta) * inv_fi;
                    eval_ylmbas(
                        self.lmax,
                        &self.facs,
                        &sij,
                        &mut ws.basloc,
                        &mut ws.plm,
                        &mut ws.vcos,
                        &mut ws.vsin,
                    );
                    let sig_j = &x[jat * self.nylm..(jat + 1) * self.nylm];
                    acc += oij * self.intmlp(tij, sig_j, &ws.basloc);
                }
                if acc != 0.0 {
                    let weight = -self.w[its] * acc;
                    let bas = &self.basis[its * self.nylm..(its + 1) * self.nylm];
                    for ilm in 0..self.nylm {
                        dst[ilm] += bas[ilm] * weight;
                    }
                }
            }
        }
        Ok(())
    }

    /// Assemble the adjoint off-diagonal action on sphere `iat` from grid-expanded `xi` (`nat * ngrid`).
    pub fn adjrhs_into(
        &self,
        iat: usize,
        xi_grid: &[f64],
        out: &mut [f64],
        ws: &mut DdWorkspace,
    ) -> SolvationResult<()> {
        if iat >= self.nat || xi_grid.len() != self.nat * self.ngrid || out.len() != self.nylm {
            return Err(SolvationError::InvalidInput(
                "ddCOSMO adjrhs argument dimension mismatch".into(),
            ));
        }
        out.fill(0.0);
        let inv_ri = 1.0 / self.radii[iat];
        let pi = self.positions[iat];
        for &jat in &self.nl[self.inl[iat]..self.inl[iat + 1]] {
            let rj = self.radii[jat];
            let pj = self.positions[jat];
            let row_j = jat * self.ngrid;
            for ig in 0..self.ngrid {
                let g = self.grid[ig];
                let vx = pj[0] + rj * g[0] - pi[0];
                let vy = pj[1] + rj * g[1] - pi[1];
                let vz = pj[2] + rj * g[2] - pi[2];
                let vvji = (vx * vx + vy * vy + vz * vz).sqrt();
                if vvji <= 1.0e-14 {
                    continue;
                }
                let tji = vvji * inv_ri;
                if tji >= 1.0 {
                    continue;
                }
                let inv_vv = 1.0 / vvji;
                let sji = [vx * inv_vv, vy * inv_vv, vz * inv_vv];
                let xji = fsw(tji, self.eta);
                let fi_j = self.fi[row_j + ig];
                let oji = if fi_j > 1.0 { xji / fi_j } else { xji };
                eval_ylmbas(
                    self.lmax,
                    &self.facs,
                    &sji,
                    &mut ws.basloc,
                    &mut ws.plm,
                    &mut ws.vcos,
                    &mut ws.vsin,
                );
                let fac = self.w[ig] * xi_grid[row_j + ig] * oji;
                let mut t = 1.0;
                for l in 0..=self.lmax {
                    let ffac = fac * t / self.facl[l];
                    let start = l * l;
                    let end = start + (2 * l + 1);
                    for idx in start..end {
                        out[idx] += ffac * ws.basloc[idx];
                    }
                    t *= tji;
                }
            }
        }
        Ok(())
    }

    /// Apply the negative off-diagonal adjoint operator `L_off^T x` (so `L^T x = D x + lstarx(x)`).
    pub fn apply_lstarx(
        &self,
        x: &[f64],
        out: &mut [f64],
        ws: &mut DdWorkspace,
    ) -> SolvationResult<()> {
        let ndof = self.nat * self.nylm;
        if x.len() != ndof || out.len() != ndof {
            return Err(SolvationError::InvalidInput(
                "ddCOSMO lstarx vector length mismatch".into(),
            ));
        }
        for iat in 0..self.nat {
            let xi_atom = &mut ws.xi_grid[iat * self.ngrid..(iat + 1) * self.ngrid];
            let x_atom = &x[iat * self.nylm..(iat + 1) * self.nylm];
            for ig in 0..self.ngrid {
                let bas = &self.basis[ig * self.nylm..(ig + 1) * self.nylm];
                let mut dot = 0.0;
                for ilm in 0..self.nylm {
                    dot += bas[ilm] * x_atom[ilm];
                }
                xi_atom[ig] = dot;
            }
        }
        for iat in 0..self.nat {
            let dst = &mut out[iat * self.nylm..(iat + 1) * self.nylm];
            dst.fill(0.0);
            let inv_ri = 1.0 / self.radii[iat];
            let pi = self.positions[iat];
            for &jat in &self.nl[self.inl[iat]..self.inl[iat + 1]] {
                let rj = self.radii[jat];
                let pj = self.positions[jat];
                let row_j = jat * self.ngrid;
                for ig in 0..self.ngrid {
                    let g = self.grid[ig];
                    let vx = pj[0] + rj * g[0] - pi[0];
                    let vy = pj[1] + rj * g[1] - pi[1];
                    let vz = pj[2] + rj * g[2] - pi[2];
                    let vvji = (vx * vx + vy * vy + vz * vz).sqrt();
                    if vvji <= 1.0e-14 {
                        continue;
                    }
                    let tji = vvji * inv_ri;
                    if tji >= 1.0 {
                        continue;
                    }
                    let inv_vv = 1.0 / vvji;
                    let sji = [vx * inv_vv, vy * inv_vv, vz * inv_vv];
                    let xji = fsw(tji, self.eta);
                    let fi_j = self.fi[row_j + ig];
                    let oji = if fi_j > 1.0 { xji / fi_j } else { xji };
                    eval_ylmbas(
                        self.lmax,
                        &self.facs,
                        &sji,
                        &mut ws.basloc,
                        &mut ws.plm,
                        &mut ws.vcos,
                        &mut ws.vsin,
                    );
                    let fac = -self.w[ig] * ws.xi_grid[row_j + ig] * oji;
                    let mut t = 1.0;
                    for l in 0..=self.lmax {
                        let ffac = fac * t / self.facl[l];
                        let start = l * l;
                        let end = start + (2 * l + 1);
                        for idx in start..end {
                            dst[idx] += ffac * ws.basloc[idx];
                        }
                        t *= tji;
                    }
                }
            }
        }
        Ok(())
    }

    /// Sphere-local `H^{-1/2}` norm for a single sphere multipole slice (`nylm`).
    pub fn hsnorm(&self, u: &[f64]) -> f64 {
        let mut sum = 0.0;
        for l in 0..=self.lmax {
            let fac = 1.0 / (1.0 + l as f64);
            let start = l * l;
            let end = start + (2 * l + 1);
            let mut lsum = 0.0;
            for idx in start..end {
                lsum += u[idx] * u[idx];
            }
            sum += fac * lsum;
        }
        sum.sqrt()
    }

    /// RMS `H^{-1/2}` norm over all spheres (`nat * nylm`).
    pub fn hnorm(&self, x: &[f64]) -> f64 {
        let mut sum_sq = 0.0;
        for iat in 0..self.nat {
            let u = &x[iat * self.nylm..(iat + 1) * self.nylm];
            let mut sphere_sq = 0.0;
            for l in 0..=self.lmax {
                let fac = 1.0 / (1.0 + l as f64);
                let start = l * l;
                let end = start + (2 * l + 1);
                let mut lsum = 0.0;
                for idx in start..end {
                    lsum += u[idx] * u[idx];
                }
                sphere_sq += fac * lsum;
            }
            sum_sq += sphere_sq;
        }
        (sum_sq / self.nat as f64).sqrt()
    }

    /// Solve the primal equation `L X = rhs` with the configured tolerance, max_iter, and DIIS.
    pub fn solve_primal(
        &self,
        rhs: &[f64],
        initial: Option<&[f64]>,
        ws: &mut DdWorkspace,
    ) -> SolvationResult<(Vec<f64>, DdSolveInfo)> {
        self.solve_linear_system(
            rhs,
            initial,
            self.max_iter,
            self.tolerance,
            self.diis_max,
            false,
            ws,
        )
    }

    /// Solve the primal equation `L X = rhs` with explicit solver parameters.
    pub fn solve_primal_with(
        &self,
        rhs: &[f64],
        initial: Option<&[f64]>,
        max_iter: usize,
        tol: f64,
        diis_max: usize,
        ws: &mut DdWorkspace,
    ) -> SolvationResult<(Vec<f64>, DdSolveInfo)> {
        self.solve_linear_system(rhs, initial, max_iter, tol, diis_max, false, ws)
    }

    /// Solve the adjoint equation `L^T S = psi` with the configured tolerance, max_iter, and DIIS.
    pub fn solve_adjoint(
        &self,
        psi: &[f64],
        initial: Option<&[f64]>,
        ws: &mut DdWorkspace,
    ) -> SolvationResult<(Vec<f64>, DdSolveInfo)> {
        self.solve_linear_system(
            psi,
            initial,
            self.max_iter,
            self.tolerance,
            self.diis_max,
            true,
            ws,
        )
    }

    /// Solve the adjoint equation `L^T S = psi` with explicit solver parameters.
    pub fn solve_adjoint_with(
        &self,
        psi: &[f64],
        initial: Option<&[f64]>,
        max_iter: usize,
        tol: f64,
        diis_max: usize,
        ws: &mut DdWorkspace,
    ) -> SolvationResult<(Vec<f64>, DdSolveInfo)> {
        self.solve_linear_system(psi, initial, max_iter, tol, diis_max, true, ws)
    }

    #[allow(clippy::too_many_arguments)]
    fn solve_linear_system(
        &self,
        rhs: &[f64],
        initial: Option<&[f64]>,
        max_iter: usize,
        tol: f64,
        diis_max: usize,
        adjoint: bool,
        ws: &mut DdWorkspace,
    ) -> SolvationResult<(Vec<f64>, DdSolveInfo)> {
        let ndof = self.nat * self.nylm;
        if rhs.len() != ndof {
            return Err(SolvationError::InvalidInput(
                "ddCOSMO RHS vector length mismatch".into(),
            ));
        }
        let mut current = vec![0.0; ndof];
        if let Some(init) = initial {
            if init.len() != ndof {
                return Err(SolvationError::InvalidInput(
                    "ddCOSMO initial guess length mismatch".into(),
                ));
            }
            current.copy_from_slice(init);
        } else {
            self.apply_diagonal_inverse(rhs, &mut current)?;
        }

        let mut diis = (diis_max > 0).then(|| DiisHistory::new(diis_max, ndof));
        let mut offdiag = vec![0.0; ndof];
        let mut trial_rhs = vec![0.0; ndof];
        let mut next = vec![0.0; ndof];
        let mut delta = vec![0.0; ndof];
        let mut residual = f64::INFINITY;
        let mut converged = false;
        let mut iterations = 0usize;

        for iter in 0..max_iter {
            if adjoint {
                self.apply_lstarx(&current, &mut offdiag, ws)?;
            } else {
                self.apply_lx(&current, &mut offdiag, ws)?;
            }
            for i in 0..ndof {
                trial_rhs[i] = rhs[i] - offdiag[i];
            }
            self.apply_diagonal_inverse(&trial_rhs, &mut next)?;
            for i in 0..ndof {
                delta[i] = next[i] - current[i];
            }
            let jacobi_res = self.hnorm(&delta);
            if jacobi_res <= tol {
                current.copy_from_slice(&next);
                residual = jacobi_res;
                iterations = iter + 1;
                converged = true;
                break;
            }

            if let Some(diis_state) = diis.as_mut() {
                diis_state.push_and_extrapolate(&mut next, &delta);
            }
            residual = jacobi_res;
            current.copy_from_slice(&next);
            iterations = iter + 1;
        }

        Ok((
            current,
            DdSolveInfo {
                iterations,
                residual,
                converged,
            },
        ))
    }

    /// Cavity-point intermediate `xi_c = w_g * u_{i,g} * dot(Y(:,g), S_i)` (`P_u^T S`).
    pub fn cavity_xi(&self, adjoint: &[f64]) -> SolvationResult<Vec<f64>> {
        if adjoint.len() != self.nat * self.nylm {
            return Err(SolvationError::InvalidInput(
                "ddCOSMO adjoint coefficient length mismatch".into(),
            ));
        }
        let mut xi = vec![0.0; self.ncav];
        for (ic, &(iat, ig)) in self.cavity_owners.iter().enumerate() {
            let bas = &self.basis[ig * self.nylm..(ig + 1) * self.nylm];
            let s_atom = &adjoint[iat * self.nylm..(iat + 1) * self.nylm];
            let mut dot = 0.0;
            for ilm in 0..self.nylm {
                dot += bas[ilm] * s_atom[ilm];
            }
            xi[ic] = self.w[ig] * self.ui[iat * self.ngrid + ig] * dot;
        }
        Ok(xi)
    }

    /// Cavity-point scaled intermediate `zeta_c = keps * xi_c` using this operator's `keps`.
    pub fn cavity_zeta(&self, adjoint: &[f64]) -> SolvationResult<Vec<f64>> {
        self.cavity_zeta_with_keps(self.keps, adjoint)
    }

    /// Cavity-point scaled intermediate `zeta_c = keps * xi_c` with an explicit `keps`.
    pub fn cavity_zeta_with_keps(&self, keps: f64, adjoint: &[f64]) -> SolvationResult<Vec<f64>> {
        let mut zeta = self.cavity_xi(adjoint)?;
        for v in &mut zeta {
            *v *= keps;
        }
        Ok(zeta)
    }

    /// Analytic operator-switching and `L`-matrix nuclear gradient contraction:
    /// `keps * ( <S, -(dR u) phi> - <S, (dR L) sigma> )` in hartree/bohr.
    ///
    /// Identical to `tblite`'s `get_deriv(keps, phi, sigma, s)`.
    pub fn contract_operator_gradient(
        &self,
        keps: f64,
        phi_cav: &[f64],
        sigma: &[f64],
        adjoint: &[f64],
        ws: &mut DdWorkspace,
    ) -> SolvationResult<Vec<[f64; 3]>> {
        let ndof = self.nat * self.nylm;
        if sigma.len() != ndof || adjoint.len() != ndof || phi_cav.len() != self.ncav {
            return Err(SolvationError::InvalidInput(
                "ddCOSMO operator gradient input dimension mismatch".into(),
            ));
        }

        // Expand S onto full sphere grids: xi_grid[iat * ngrid + ig] = Y(:, ig) . S[:, iat]
        for iat in 0..self.nat {
            let xi_atom = &mut ws.xi_grid[iat * self.ngrid..(iat + 1) * self.ngrid];
            let s_atom = &adjoint[iat * self.nylm..(iat + 1) * self.nylm];
            for ig in 0..self.ngrid {
                let bas = &self.basis[ig * self.nylm..(ig + 1) * self.nylm];
                let mut dot = 0.0;
                for ilm in 0..self.nylm {
                    dot += bas[ilm] * s_atom[ilm];
                }
                xi_atom[ig] = dot;
            }
        }

        // Expand phi_cav onto full sphere grids (0 where ui == 0).
        ws.phi_grid.fill(0.0);
        for (ic, &(iat, ig)) in self.cavity_owners.iter().enumerate() {
            ws.phi_grid[iat * self.ngrid + ig] = phi_cav[ic];
        }

        let mut grad = vec![[0.0; 3]; self.nat];
        for iat in 0..self.nat {
            let fa = self.fdoka_inner(iat, sigma, ws);
            let fb = self.fdokb_inner(iat, sigma, ws);
            let fg = self.fdoga_inner(iat, ws);
            grad[iat] = [
                keps * (fa[0] + fb[0] + fg[0]),
                keps * (fa[1] + fb[1] + fg[1]),
                keps * (fa[2] + fb[2] + fg[2]),
            ];
        }
        Ok(grad)
    }

    /// Expose individual `fdoka` sphere derivative contribution (for diagnostics / `ctb.rs`).
    pub fn fdoka(
        &self,
        iat: usize,
        sigma: &[f64],
        xi_atom: &[f64],
        ws: &mut DdWorkspace,
    ) -> SolvationResult<[f64; 3]> {
        if iat >= self.nat || sigma.len() != self.nat * self.nylm || xi_atom.len() != self.ngrid {
            return Err(SolvationError::InvalidInput(
                "ddCOSMO fdoka argument dimension mismatch".into(),
            ));
        }
        ws.xi_grid[iat * self.ngrid..(iat + 1) * self.ngrid].copy_from_slice(xi_atom);
        Ok(self.fdoka_inner(iat, sigma, ws))
    }

    /// Expose individual `fdokb` sphere derivative contribution (for diagnostics / `ctb.rs`).
    pub fn fdokb(
        &self,
        iat: usize,
        sigma: &[f64],
        xi_grid: &[f64],
        ws: &mut DdWorkspace,
    ) -> SolvationResult<[f64; 3]> {
        if iat >= self.nat
            || sigma.len() != self.nat * self.nylm
            || xi_grid.len() != self.nat * self.ngrid
        {
            return Err(SolvationError::InvalidInput(
                "ddCOSMO fdokb argument dimension mismatch".into(),
            ));
        }
        ws.xi_grid.copy_from_slice(xi_grid);
        Ok(self.fdokb_inner(iat, sigma, ws))
    }

    /// Expose individual `fdoga` sphere derivative contribution (for diagnostics / `ctb.rs`).
    pub fn fdoga(
        &self,
        iat: usize,
        xi_grid: &[f64],
        phi_grid: &[f64],
        ws: &mut DdWorkspace,
    ) -> SolvationResult<[f64; 3]> {
        if iat >= self.nat
            || xi_grid.len() != self.nat * self.ngrid
            || phi_grid.len() != self.nat * self.ngrid
        {
            return Err(SolvationError::InvalidInput(
                "ddCOSMO fdoga argument dimension mismatch".into(),
            ));
        }
        ws.xi_grid.copy_from_slice(xi_grid);
        ws.phi_grid.copy_from_slice(phi_grid);
        Ok(self.fdoga_inner(iat, ws))
    }

    fn fdoka_inner(&self, iat: usize, sigma: &[f64], ws: &mut DdWorkspace) -> [f64; 3] {
        let tlow = 1.0 - self.eta;
        let ri = self.radii[iat];
        let pi = self.positions[iat];
        let row = iat * self.ngrid;
        let neighbors = &self.nl[self.inl[iat]..self.inl[iat + 1]];
        if neighbors.is_empty() {
            return [0.0; 3];
        }

        let mut fx = [0.0; 3];
        for ig in 0..self.ngrid {
            let g = self.grid[ig];
            let px = pi[0] + ri * g[0];
            let py = pi[1] + ri * g[1];
            let pz = pi[2] + ri * g[2];
            let fi_val = self.fi[row + ig];
            let zi_val = self.zi[row + ig];
            let mut va = [0.0; 3];

            for &jat in neighbors {
                let pj = self.positions[jat];
                let vx = px - pj[0];
                let vy = py - pj[1];
                let vz = pz - pj[2];
                let vvij = (vx * vx + vy * vy + vz * vz).sqrt();
                if vvij <= 1.0e-14 {
                    continue;
                }
                let inv_rj = 1.0 / self.radii[jat];
                let tij = vvij * inv_rj;
                if tij >= 1.0 {
                    continue;
                }
                let inv_vv = 1.0 / vvij;
                let sij = [vx * inv_vv, vy * inv_vv, vz * inv_vv];
                eval_dbasis(
                    self.lmax,
                    &self.facs,
                    &sij,
                    &mut ws.basloc,
                    &mut ws.dbsloc,
                    &mut ws.plm,
                    &mut ws.vcos,
                    &mut ws.vsin,
                );
                let sig_j = &sigma[jat * self.nylm..(jat + 1) * self.nylm];
                let mut alp = [0.0; 3];
                let mut t = 1.0;
                for l in 1..=self.lmax {
                    let fl = l as f64;
                    let fac = t / self.facl[l];
                    let start = l * l;
                    let end = start + (2 * l + 1);
                    for idx in start..end {
                        let f2 = fac * sig_j[idx];
                        let f1 = f2 * fl * ws.basloc[idx];
                        let db = ws.dbsloc[idx];
                        alp[0] += f1 * sij[0] + f2 * db[0];
                        alp[1] += f1 * sij[1] + f2 * db[1];
                        alp[2] += f1 * sij[2] + f2 * db[2];
                    }
                    t *= tij;
                }

                let beta = self.intmlp(tij, sig_j, &ws.basloc);
                let xij = fsw(tij, self.eta);
                let (oij, f2) = if fi_val > 1.0 {
                    let oij = xij / fi_val;
                    (oij, -oij / fi_val)
                } else {
                    (xij, 0.0)
                };
                let f1 = oij * inv_rj;
                va[0] += f1 * alp[0] + beta * f2 * zi_val[0];
                va[1] += f1 * alp[1] + beta * f2 * zi_val[1];
                va[2] += f1 * alp[2] + beta * f2 * zi_val[2];

                if tij > tlow {
                    let mut f3 = beta * dfsw(tij, self.eta) * inv_rj;
                    if fi_val > 1.0 {
                        f3 /= fi_val;
                    }
                    va[0] += f3 * sij[0];
                    va[1] += f3 * sij[1];
                    va[2] += f3 * sij[2];
                }
            }

            let scale = self.w[ig] * ws.xi_grid[row + ig];
            fx[0] += scale * va[0];
            fx[1] += scale * va[1];
            fx[2] += scale * va[2];
        }
        fx
    }

    fn fdokb_inner(&self, iat: usize, sigma: &[f64], ws: &mut DdWorkspace) -> [f64; 3] {
        let tlow = 1.0 - self.eta;
        let inv_ri = 1.0 / self.radii[iat];
        let pi = self.positions[iat];
        let sig_i = &sigma[iat * self.nylm..(iat + 1) * self.nylm];
        let neighbors = &self.nl[self.inl[iat]..self.inl[iat + 1]];
        if neighbors.is_empty() {
            return [0.0; 3];
        }

        let mut fx = [0.0; 3];
        for ig in 0..self.ngrid {
            let g = self.grid[ig];
            let mut vb = [0.0; 3];
            let mut vc = [0.0; 3];

            for &jat in neighbors {
                let rj = self.radii[jat];
                let pj = self.positions[jat];
                let qx = pj[0] + rj * g[0];
                let qy = pj[1] + rj * g[1];
                let qz = pj[2] + rj * g[2];
                let vx = qx - pi[0];
                let vy = qy - pi[1];
                let vz = qz - pi[2];
                let vvji = (vx * vx + vy * vy + vz * vz).sqrt();
                if vvji <= 1.0e-14 {
                    continue;
                }
                let tji = vvji * inv_ri;
                if tji > 1.0 {
                    continue;
                }
                let inv_vv = 1.0 / vvji;
                let sji = [vx * inv_vv, vy * inv_vv, vz * inv_vv];
                eval_dbasis(
                    self.lmax,
                    &self.facs,
                    &sji,
                    &mut ws.basloc,
                    &mut ws.dbsloc,
                    &mut ws.plm,
                    &mut ws.vcos,
                    &mut ws.vsin,
                );
                let mut alp = [0.0; 3];
                let mut t = 1.0;
                for l in 1..=self.lmax {
                    let fl = l as f64;
                    let fac = t / self.facl[l];
                    let start = l * l;
                    let end = start + (2 * l + 1);
                    for idx in start..end {
                        let f2 = fac * sig_i[idx];
                        let f1 = f2 * fl * ws.basloc[idx];
                        let db = ws.dbsloc[idx];
                        alp[0] += f1 * sji[0] + f2 * db[0];
                        alp[1] += f1 * sji[1] + f2 * db[1];
                        alp[2] += f1 * sji[2] + f2 * db[2];
                    }
                    t *= tji;
                }

                let row_j = jat * self.ngrid;
                let fi_j = self.fi[row_j + ig];
                let xi_j = ws.xi_grid[row_j + ig];
                let xji = fsw(tji, self.eta);
                let oji = if fi_j > 1.0 { xji / fi_j } else { xji };
                let f1 = oji * inv_ri * xi_j;
                vb[0] += f1 * alp[0];
                vb[1] += f1 * alp[1];
                vb[2] += f1 * alp[2];

                if tji > tlow {
                    let beta = self.intmlp(tji, sig_i, &ws.basloc);
                    let (di, fac) = if fi_j > 1.0 {
                        let di = 1.0 / fi_j;
                        (di, di * xji)
                    } else {
                        (1.0, 0.0)
                    };
                    let df = dfsw(tji, self.eta);
                    if fi_j > 1.0 {
                        let mut proc_k = false;
                        let mut b = 0.0;
                        for &kat in &self.nl[self.inl[jat]..self.inl[jat + 1]] {
                            if kat == iat {
                                continue;
                            }
                            let pk = self.positions[kat];
                            let vjkx = qx - pk[0];
                            let vjky = qy - pk[1];
                            let vjkz = qz - pk[2];
                            let vvjk = (vjkx * vjkx + vjky * vjky + vjkz * vjkz).sqrt();
                            if vvjk <= 1.0e-14 {
                                continue;
                            }
                            let tjk = vvjk / self.radii[kat];
                            if tjk <= 1.0 {
                                proc_k = true;
                                let inv_jk = 1.0 / vvjk;
                                let sjk = [vjkx * inv_jk, vjky * inv_jk, vjkz * inv_jk];
                                eval_ylmbas(
                                    self.lmax,
                                    &self.facs,
                                    &sjk,
                                    &mut ws.basloc,
                                    &mut ws.plm,
                                    &mut ws.vcos,
                                    &mut ws.vsin,
                                );
                                let sig_k = &sigma[kat * self.nylm..(kat + 1) * self.nylm];
                                b += self.intmlp(tjk, sig_k, &ws.basloc) * fsw(tjk, self.eta);
                            }
                        }
                        if proc_k {
                            let g2 = di * di * df * inv_ri * xi_j * b;
                            vc[0] += g2 * sji[0];
                            vc[1] += g2 * sji[1];
                            vc[2] += g2 * sji[2];
                        }
                    }

                    let f2 = (1.0 - fac) * di * df * inv_ri * xi_j * beta;
                    vb[0] += f2 * sji[0];
                    vb[1] += f2 * sji[1];
                    vb[2] += f2 * sji[2];
                }
            }

            let w = self.w[ig];
            fx[0] -= w * (vb[0] - vc[0]);
            fx[1] -= w * (vb[1] - vc[1]);
            fx[2] -= w * (vb[2] - vc[2]);
        }
        fx
    }

    fn fdoga_inner(&self, iat: usize, ws: &DdWorkspace) -> [f64; 3] {
        let tlow = 1.0 - self.eta;
        let inv_ri = 1.0 / self.radii[iat];
        let pi = self.positions[iat];
        let row = iat * self.ngrid;
        let neighbors = &self.nl[self.inl[iat]..self.inl[iat + 1]];

        let mut fx = [0.0; 3];
        for ig in 0..self.ngrid {
            let mut alp = [0.0; 3];
            let ui_val = self.ui[row + ig];
            if ui_val > 0.0 && ui_val < 1.0 {
                let pref = ws.phi_grid[row + ig] * ws.xi_grid[row + ig];
                let zi_val = self.zi[row + ig];
                alp[0] += pref * zi_val[0];
                alp[1] += pref * zi_val[1];
                alp[2] += pref * zi_val[2];
            }

            let g = self.grid[ig];
            for &jat in neighbors {
                let row_j = jat * self.ngrid;
                if self.ui[row_j + ig] <= 0.0 {
                    continue;
                }
                let rj = self.radii[jat];
                let pj = self.positions[jat];
                let vx = pj[0] + rj * g[0] - pi[0];
                let vy = pj[1] + rj * g[1] - pi[1];
                let vz = pj[2] + rj * g[2] - pi[2];
                let vvji = (vx * vx + vy * vy + vz * vz).sqrt();
                if vvji <= 1.0e-14 {
                    continue;
                }
                let tji = vvji * inv_ri;
                if !(tji < 1.0 && tji > tlow) {
                    continue;
                }
                let pref = (-dfsw(tji, self.eta) * inv_ri / vvji)
                    * ws.phi_grid[row_j + ig]
                    * ws.xi_grid[row_j + ig];
                alp[0] += pref * vx;
                alp[1] += pref * vy;
                alp[2] += pref * vz;
            }

            let w = self.w[ig];
            fx[0] += w * alp[0];
            fx[1] += w * alp[1];
            fx[2] += w * alp[2];
        }
        fx
    }

    // ---- Point-charge convenience routines (g-xTB, SolvatedCalculator, tblite CPCM) ----

    /// Electrostatic potential `phi_c = sum_a q_a / |c_c - R_a|` at exposed cavity points.
    pub fn point_charge_phi(&self, charges: &[f64]) -> SolvationResult<Vec<f64>> {
        if charges.len() != self.nat {
            return Err(SolvationError::InvalidInput(format!(
                "ddCOSMO point charge length {} does not match natoms {}",
                charges.len(),
                self.nat
            )));
        }
        let mut phi = vec![0.0; self.ncav];
        for (ic, c) in self.ccav.iter().enumerate() {
            let mut v = 0.0;
            for (a, &q) in charges.iter().enumerate() {
                if q == 0.0 {
                    continue;
                }
                let p = self.positions[a];
                let dx = c[0] - p[0];
                let dy = c[1] - p[1];
                let dz = c[2] - p[2];
                v += q / (dx * dx + dy * dy + dz * dz).sqrt();
            }
            phi[ic] = v;
        }
        Ok(phi)
    }

    /// Monopole multipolar vector `Psi_{a,00} = sqrt(4π) * q_a` (zeros for `l > 0`).
    pub fn point_charge_psi(&self, charges: &[f64]) -> SolvationResult<Vec<f64>> {
        if charges.len() != self.nat {
            return Err(SolvationError::InvalidInput(format!(
                "ddCOSMO point charge length {} does not match natoms {}",
                charges.len(),
                self.nat
            )));
        }
        let mut psi = vec![0.0; self.nat * self.nylm];
        for (a, &q) in charges.iter().enumerate() {
            psi[a * self.nylm] = SQRT_4PI * q;
        }
        Ok(psi)
    }

    /// Solve primal + adjoint ddCOSMO systems for atomic point charges `charges`.
    pub fn solve_point_charges(
        &self,
        charges: &[f64],
        initial_sigma: Option<&[f64]>,
        initial_adjoint: Option<&[f64]>,
        ws: &mut DdWorkspace,
    ) -> SolvationResult<DdPointSolution> {
        let phi = self.point_charge_phi(charges)?;
        let rhs = self.project_potential(&phi)?;
        let psi = self.point_charge_psi(charges)?;
        let (sigma, primal_info) = self.solve_primal(&rhs, initial_sigma, ws)?;
        if !primal_info.converged {
            return Err(SolvationError::ConvergenceFailed(format!(
                "ddCOSMO primal solver did not converge in {} iterations (residual {:.3e})",
                primal_info.iterations, primal_info.residual
            )));
        }
        let (adjoint, adjoint_info) = self.solve_adjoint(&psi, initial_adjoint, ws)?;
        if !adjoint_info.converged {
            return Err(SolvationError::ConvergenceFailed(format!(
                "ddCOSMO adjoint solver did not converge in {} iterations (residual {:.3e})",
                adjoint_info.iterations, adjoint_info.residual
            )));
        }

        let zeta = self.cavity_zeta(&adjoint)?;
        let mut potential = vec![0.0; self.nat];
        let mut atom_energies = vec![0.0; self.nat];
        for a in 0..self.nat {
            let p = self.positions[a];
            let mut jt_zeta = 0.0;
            for (ic, c) in self.ccav.iter().enumerate() {
                let dx = c[0] - p[0];
                let dy = c[1] - p[1];
                let dz = c[2] - p[2];
                jt_zeta += zeta[ic] / (dx * dx + dy * dy + dz * dz).sqrt();
            }
            let sigma0 = sigma[a * self.nylm];
            potential[a] = self.keps * SQRT_4PI * sigma0 - jt_zeta;
            atom_energies[a] = self.keps * SQRT_4PI * charges[a] * sigma0;
        }
        let energy = atom_energies.iter().sum();

        Ok(DdPointSolution {
            energy,
            atom_energies,
            potential,
            phi,
            sigma,
            adjoint,
            primal_info,
            adjoint_info,
        })
    }

    /// Analytic nuclear gradient `dE/dR` (hartree/bohr) for atomic point charges.
    pub fn point_charge_gradient(
        &self,
        charges: &[f64],
        phi_cav: &[f64],
        sigma: &[f64],
        adjoint: &[f64],
        ws: &mut DdWorkspace,
    ) -> SolvationResult<Vec<[f64; 3]>> {
        self.point_charge_bilinear_gradient(charges, phi_cav, sigma, adjoint, ws)
    }

    /// Analytic nuclear gradient of the bilinear form `keps * <Psi(p), L^{-1}(-P_u J q)>`,
    /// where `(primal_charges, phi_cav, sigma)` come from `q` and `adjoint` solves `L^T S = Psi(p)`.
    pub fn point_charge_bilinear_gradient(
        &self,
        primal_charges: &[f64],
        phi_cav: &[f64],
        sigma: &[f64],
        adjoint: &[f64],
        ws: &mut DdWorkspace,
    ) -> SolvationResult<Vec<[f64; 3]>> {
        if primal_charges.len() != self.nat {
            return Err(SolvationError::InvalidInput(
                "ddCOSMO primal_charges length mismatch".into(),
            ));
        }
        let mut grad = self.contract_operator_gradient(self.keps, phi_cav, sigma, adjoint, ws)?;
        let zeta = self.cavity_zeta(adjoint)?;

        for (ic, &(host_atom, _ig)) in self.cavity_owners.iter().enumerate() {
            let zc = zeta[ic];
            if zc == 0.0 {
                continue;
            }
            let c = self.ccav[ic];
            for (src_atom, &q) in primal_charges.iter().enumerate() {
                if q == 0.0 {
                    continue;
                }
                let p = self.positions[src_atom];
                let dx = c[0] - p[0];
                let dy = c[1] - p[1];
                let dz = c[2] - p[2];
                let r2 = dx * dx + dy * dy + dz * dz;
                let f = zc * q / (r2 * r2.sqrt());
                // Cavity-point motion on host_atom: +zeta_c * E_cav(c)
                grad[host_atom][0] += f * dx;
                grad[host_atom][1] += f * dy;
                grad[host_atom][2] += f * dz;
                // Source-atom motion on src_atom: +q_a * E_nuc(R_a) = -zeta_c * q_a * (c - R_a)/r^3
                grad[src_atom][0] -= f * dx;
                grad[src_atom][1] -= f * dy;
                grad[src_atom][2] -= f * dz;
            }
        }
        Ok(grad)
    }

    /// Assemble the exact symmetric `(nat, nat)` point-charge response matrix `G` such that
    /// `E(q) = 0.5 * q^T G q` and `dE/dq = G q`.
    ///
    /// Performs `nat` sparse-monopole adjoint solves (`O(nat * N)` total) — intended for
    /// small-to-medium systems (`nat <= dense_limit`) such as resident GPU g-xTB SCF.
    pub fn condense_response_matrix(&self) -> SolvationResult<DMatrix<f64>> {
        let mut ws = self.workspace();
        let mut psi_unit = vec![0.0; self.nat * self.nylm];
        let mut c_mat = DMatrix::<f64>::zeros(self.nat, self.nat);

        for a in 0..self.nat {
            psi_unit.fill(0.0);
            psi_unit[a * self.nylm] = SQRT_4PI;
            let (adj_a, info) = self.solve_adjoint(&psi_unit, None, &mut ws)?;
            if !info.converged {
                return Err(SolvationError::ConvergenceFailed(format!(
                    "ddCOSMO condense adjoint solve for atom {a} failed to converge (residual {:.3e})",
                    info.residual
                )));
            }
            let xi_a = self.cavity_xi(&adj_a)?;
            for b in 0..self.nat {
                let pb = self.positions[b];
                let mut sum = 0.0;
                for (ic, c) in self.ccav.iter().enumerate() {
                    let dx = c[0] - pb[0];
                    let dy = c[1] - pb[1];
                    let dz = c[2] - pb[2];
                    sum += xi_a[ic] / (dx * dx + dy * dy + dz * dz).sqrt();
                }
                c_mat[(a, b)] = sum;
            }
        }

        let mut g = DMatrix::<f64>::zeros(self.nat, self.nat);
        for a in 0..self.nat {
            for b in 0..=a {
                let val = -self.keps * (c_mat[(a, b)] + c_mat[(b, a)]);
                g[(a, b)] = val;
                g[(b, a)] = val;
            }
        }
        Ok(g)
    }

    /// Exact mixed nuclear-charge derivative matrix `M` of shape `(3 * nat, nat)`:
    /// `M[(3 * B + alpha, a)] = d(G q)_a / dR_{B, alpha} = d^2 E / (dR_{B, alpha} dq_a)`.
    pub fn point_charge_mixed_geometry_response(
        &self,
        charges: &[f64],
    ) -> SolvationResult<DMatrix<f64>> {
        if charges.len() != self.nat {
            return Err(SolvationError::InvalidInput(
                "ddCOSMO charge length mismatch".into(),
            ));
        }
        let mut ws = self.workspace();
        let sol = self.solve_point_charges(charges, None, None, &mut ws)?;
        let mut mixed = DMatrix::<f64>::zeros(3 * self.nat, self.nat);
        let mut psi_unit = vec![0.0; self.nat * self.nylm];
        let mut unit_q = vec![0.0; self.nat];

        for a in 0..self.nat {
            // Term 1: d/dR [ B(e_a, q) ] with primal = q and adjoint = L^{-T} M e_a
            psi_unit.fill(0.0);
            psi_unit[a * self.nylm] = SQRT_4PI;
            let (adj_a, adj_info) = self.solve_adjoint(&psi_unit, None, &mut ws)?;
            if !adj_info.converged {
                return Err(SolvationError::ConvergenceFailed(format!(
                    "ddCOSMO mixed response adjoint solve for atom {a} did not converge"
                )));
            }
            let g1 = self
                .point_charge_bilinear_gradient(charges, &sol.phi, &sol.sigma, &adj_a, &mut ws)?;

            // Term 2: d/dR [ B(q, e_a) ] with primal = e_a and adjoint = S(q)
            unit_q.fill(0.0);
            unit_q[a] = 1.0;
            let phi_a = self.point_charge_phi(&unit_q)?;
            let rhs_a = self.project_potential(&phi_a)?;
            let (sig_a, pri_info) = self.solve_primal(&rhs_a, None, &mut ws)?;
            if !pri_info.converged {
                return Err(SolvationError::ConvergenceFailed(format!(
                    "ddCOSMO mixed response primal solve for atom {a} did not converge"
                )));
            }
            let g2 = self.point_charge_bilinear_gradient(
                &unit_q,
                &phi_a,
                &sig_a,
                &sol.adjoint,
                &mut ws,
            )?;

            for b in 0..self.nat {
                for alpha in 0..3 {
                    mixed[(3 * b + alpha, a)] = g1[b][alpha] + g2[b][alpha];
                }
            }
        }
        Ok(mixed)
    }
}

/// Spatial-binned sphere-overlap neighbor list (`dist <= r_i + r_j`), sorted per atom
/// in ascending index order for deterministic summation.
fn build_spatial_overlap_neighbors(
    positions: &[[f64; 3]],
    radii: &[f64],
) -> (Vec<usize>, Vec<usize>) {
    let nat = positions.len();
    let mut inl = vec![0usize; nat + 1];
    let mut nl = Vec::new();

    if nat <= 32 {
        for i in 0..nat {
            inl[i] = nl.len();
            let pi = positions[i];
            let ri = radii[i];
            for j in 0..nat {
                if i == j {
                    continue;
                }
                let pj = positions[j];
                let dx = pi[0] - pj[0];
                let dy = pi[1] - pj[1];
                let dz = pi[2] - pj[2];
                let rsum = ri + radii[j];
                if dx * dx + dy * dy + dz * dz <= rsum * rsum {
                    nl.push(j);
                }
            }
        }
        inl[nat] = nl.len();
        return (inl, nl);
    }

    let r_max = radii.iter().copied().fold(0.0_f64, f64::max);
    let cell_size = (2.0 * r_max).max(1.0e-6);
    let inv_cell = 1.0 / cell_size;

    let mut cells: HashMap<(i64, i64, i64), Vec<usize>> = HashMap::with_capacity(nat);
    for (idx, p) in positions.iter().enumerate() {
        let key = (
            (p[0] * inv_cell).floor() as i64,
            (p[1] * inv_cell).floor() as i64,
            (p[2] * inv_cell).floor() as i64,
        );
        cells.entry(key).or_default().push(idx);
    }

    let mut local = Vec::new();
    for i in 0..nat {
        inl[i] = nl.len();
        local.clear();
        let pi = positions[i];
        let ri = radii[i];
        let cx = (pi[0] * inv_cell).floor() as i64;
        let cy = (pi[1] * inv_cell).floor() as i64;
        let cz = (pi[2] * inv_cell).floor() as i64;
        for dx_c in -1..=1 {
            for dy_c in -1..=1 {
                for dz_c in -1..=1 {
                    if let Some(bucket) = cells.get(&(cx + dx_c, cy + dy_c, cz + dz_c)) {
                        for &j in bucket {
                            if j == i {
                                continue;
                            }
                            let pj = positions[j];
                            let dx = pi[0] - pj[0];
                            let dy = pi[1] - pj[1];
                            let dz = pi[2] - pj[2];
                            let rsum = ri + radii[j];
                            if dx * dx + dy * dy + dz * dz <= rsum * rsum {
                                local.push(j);
                            }
                        }
                    }
                }
            }
        }
        local.sort_unstable();
        nl.extend_from_slice(&local);
    }
    inl[nat] = nl.len();
    (inl, nl)
}

fn eval_polleg(lmax: usize, x: f64, y: f64, plm: &mut [f64]) {
    plm.fill(0.0);
    let mut fact = 1.0;
    let mut pmm = 1.0;
    for m in 0..=lmax {
        let ind = m * (m + 2);
        plm[ind] = pmm;
        if m == lmax {
            return;
        }
        let fm = m as f64;
        let mut pmm1 = x * (2.0 * fm + 1.0) * pmm;
        let ind2 = ind + 2 * m + 2;
        plm[ind2] = pmm1;
        let pmmo = pmm;
        for l in (m + 2)..=lmax {
            let fl = l as f64;
            let pll = (x * (2.0 * fl - 1.0) * pmm1 - (fl + fm - 1.0) * pmm) / (fl - fm);
            plm[l * l + l + m] = pll;
            pmm = pmm1;
            pmm1 = pll;
        }
        pmm = -pmmo * fact * y;
        fact += 2.0;
    }
}

fn eval_trgev(lmax: usize, x: f64, y: f64, cx: &mut [f64], sx: &mut [f64]) {
    cx[0] = 1.0;
    sx[0] = 0.0;
    if lmax == 0 {
        return;
    }
    cx[1] = x;
    sx[1] = y;
    for m in 2..=lmax {
        cx[m] = 2.0 * x * cx[m - 1] - cx[m - 2];
        sx[m] = 2.0 * x * sx[m - 1] - sx[m - 2];
    }
}

fn eval_ylmbas(
    lmax: usize,
    facs: &[f64],
    x: &[f64; 3],
    basloc: &mut [f64],
    vplm: &mut [f64],
    vcos: &mut [f64],
    vsin: &mut [f64],
) {
    let cthe = x[2].clamp(-1.0, 1.0);
    let sthe = (1.0 - cthe * cthe).max(0.0).sqrt();
    if sthe != 0.0 {
        eval_trgev(lmax, x[0] / sthe, x[1] / sthe, vcos, vsin);
    } else {
        vcos.fill(1.0);
        vsin.fill(0.0);
    }
    eval_polleg(lmax, cthe, sthe, vplm);

    basloc.fill(0.0);
    for l in 0..=lmax {
        let ind = l * l + l;
        basloc[ind] = facs[ind] * vplm[ind];
        for m in 1..=l {
            let plm = vplm[ind + m];
            basloc[ind + m] = facs[ind + m] * plm * vcos[m];
            basloc[ind - m] = facs[ind - m] * plm * vsin[m];
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_dbasis(
    lmax: usize,
    facs: &[f64],
    x: &[f64; 3],
    basloc: &mut [f64],
    dbsloc: &mut [[f64; 3]],
    vplm: &mut [f64],
    vcos: &mut [f64],
    vsin: &mut [f64],
) {
    let cthe = x[2].clamp(-1.0, 1.0);
    let sthe = (1.0 - cthe * cthe).max(0.0).sqrt();
    let (cphi, sphi) = if sthe != 0.0 {
        (x[0] / sthe, x[1] / sthe)
    } else {
        (1.0, 0.0)
    };
    let et = [cthe * cphi, cthe * sphi, -sthe];
    let ep = if sthe != 0.0 {
        [-sphi / sthe, cphi / sthe, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };

    if sthe != 0.0 {
        eval_trgev(lmax, cphi, sphi, vcos, vsin);
    } else {
        vcos.fill(1.0);
        vsin.fill(0.0);
    }
    let vc = 0.0;
    let vs = cthe;

    eval_polleg(lmax, cthe, sthe, vplm);

    basloc.fill(0.0);
    dbsloc.fill([0.0; 3]);
    for l in 0..=lmax {
        let ind = l * l + l;
        let fln = facs[ind];
        basloc[ind] = fln * vplm[ind];
        if l > 0 {
            let v1 = fln * vplm[ind + 1];
            dbsloc[ind] = [v1 * et[0], v1 * et[1], v1 * et[2]];
        }
        for m in 1..=l {
            let fln = facs[ind + m];
            let plm = fln * vplm[ind + m];
            let pp1 = if m < l { -0.5 * vplm[ind + m + 1] } else { 0.0 };
            let pm1 = 0.5 * ((l + m) as f64 * (l - m + 1) as f64 * vplm[ind + m - 1]);
            let pp = pp1 + pm1;

            basloc[ind + m] = plm * vcos[m];
            basloc[ind - m] = plm * vsin[m];

            if sthe != 0.0 {
                let mf = m as f64;
                for axis in 0..3 {
                    dbsloc[ind + m][axis] =
                        -fln * pp * vcos[m] * et[axis] - mf * plm * vsin[m] * ep[axis];
                    dbsloc[ind - m][axis] =
                        -fln * pp * vsin[m] * et[axis] + mf * plm * vcos[m] * ep[axis];
                }
            } else {
                for axis in 0..3 {
                    dbsloc[ind + m][axis] =
                        -fln * pp * vcos[m] * et[axis] - fln * pp * ep[axis] * vc;
                    dbsloc[ind - m][axis] =
                        -fln * pp * vsin[m] * et[axis] - fln * pp * ep[axis] * vs;
                }
            }
        }
    }
}

struct DiisHistory {
    nmat: usize,
    max: usize,
    x: Vec<Vec<f64>>,
    e: Vec<Vec<f64>>,
    b: Vec<f64>,
    stride: usize,
}

impl DiisHistory {
    fn new(diis_max: usize, ndof: usize) -> Self {
        let stride = diis_max + 1;
        Self {
            nmat: 1,
            max: diis_max,
            x: vec![vec![0.0; ndof]; diis_max],
            e: vec![vec![0.0; ndof]; diis_max],
            b: vec![0.0; stride * stride],
            stride,
        }
    }

    fn push_and_extrapolate(&mut self, xnew: &mut [f64], err: &[f64]) {
        if self.nmat >= self.max {
            let shift = 10.min(self.nmat.saturating_sub(1));
            let keep = self.nmat - shift;
            for j in 0..keep {
                self.x.swap(j, j + shift);
                self.e.swap(j, j + shift);
            }
            for j in 1..keep {
                for k in 1..keep {
                    self.b[j * self.stride + k] = self.b[(j + shift) * self.stride + (k + shift)];
                }
            }
            self.nmat = keep;
        }

        let slot = self.nmat - 1;
        self.x[slot].copy_from_slice(xnew);
        self.e[slot].copy_from_slice(err);

        if self.nmat == 1 {
            self.b[0] = 0.0;
            self.b[1] = 1.0;
            self.b[self.stride] = 1.0;
            self.b[self.stride + 1] = dot_slice(&self.e[0], &self.e[0]);
        } else {
            let row = self.nmat;
            self.b[row * self.stride] = 1.0;
            self.b[row] = 1.0;
            for i in 0..slot {
                let bij = dot_slice(&self.e[i], &self.e[slot]);
                self.b[row * self.stride + (i + 1)] = bij;
                self.b[(i + 1) * self.stride + row] = bij;
            }
            self.b[row * self.stride + row] = dot_slice(&self.e[slot], &self.e[slot]);
        }

        let dim = self.nmat + 1;
        let mut a = vec![0.0; dim * dim];
        for r in 0..dim {
            for c in 0..dim {
                a[r * dim + c] = self.b[r * self.stride + c];
            }
        }
        let mut rhs = vec![0.0; dim];
        rhs[0] = 1.0;

        if !solve_small_linear_system(dim, &mut a, &mut rhs) || rhs.iter().any(|v| !v.is_finite()) {
            self.nmat = 1;
            return;
        }

        xnew.fill(0.0);
        for i in 0..self.nmat {
            let c = rhs[i + 1];
            let xi = &self.x[i];
            for k in 0..xnew.len() {
                xnew[k] += c * xi[k];
            }
        }
        self.nmat += 1;
    }
}

#[inline]
fn dot_slice(a: &[f64], b: &[f64]) -> f64 {
    let mut s = 0.0;
    for i in 0..a.len() {
        s += a[i] * b[i];
    }
    s
}

/// Complete-pivoting Gauss-Jordan solve for the tiny DIIS system `(n <= 26)`.
fn solve_small_linear_system(n: usize, a: &mut [f64], b: &mut [f64]) -> bool {
    let mut indxc = vec![0usize; n];
    let mut indxr = vec![0usize; n];
    let mut piv = vec![0u8; n];

    for i in 0..n {
        let mut big = 0.0;
        let mut irow = 0;
        let mut icol = 0;
        for j in 0..n {
            if piv[j] != 0 {
                continue;
            }
            for k in 0..n {
                if piv[k] == 0 {
                    let cand = a[j * n + k].abs();
                    if cand > big {
                        big = cand;
                        irow = j;
                        icol = k;
                    }
                }
            }
        }
        if big <= 1.0e-30 {
            return false;
        }
        piv[icol] += 1;
        if irow != icol {
            for col in 0..n {
                a.swap(irow * n + col, icol * n + col);
            }
            b.swap(irow, icol);
        }
        indxr[i] = irow;
        indxc[i] = icol;
        let diag = a[icol * n + icol];
        if diag.abs() <= 1.0e-30 {
            return false;
        }
        let pinv = 1.0 / diag;
        a[icol * n + icol] = 1.0;
        for col in 0..n {
            a[icol * n + col] *= pinv;
        }
        b[icol] *= pinv;
        for row in 0..n {
            if row == icol {
                continue;
            }
            let dum = a[row * n + icol];
            a[row * n + icol] = 0.0;
            for col in 0..n {
                a[row * n + col] -= a[icol * n + col] * dum;
            }
            b[row] -= b[icol] * dum;
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    fn water_geom() -> (Vec<[f64; 3]>, Vec<u8>, Vec<f64>) {
        let pos = vec![[0.0, 0.0, 0.12], [0.0, 1.43, -0.96], [0.0, -1.43, -0.96]];
        let z = vec![8, 1, 1];
        let q = vec![-0.82, 0.41, 0.41];
        (pos, z, q)
    }

    #[test]
    fn ddcosmo_born_limit() {
        let eps = 78.3553;
        let r = 3.0;
        let q = -1.0;
        let settings = DdCosmoSettings::new(eps, CavityRadii::PerAtomBohr(vec![r]))
            .unwrap()
            .with_lmax(4)
            .unwrap()
            .with_angular_points(110)
            .unwrap();
        let dd = settings.prepare(&[[0.0, 0.0, 0.0]], &[8]).unwrap();
        let mut ws = dd.workspace();
        let sol = dd.solve_point_charges(&[q], None, None, &mut ws).unwrap();
        let exact = -0.5 * (1.0 - 1.0 / eps) * q * q / r;
        assert!((sol.energy - exact).abs() < 1.0e-13);
        assert!((sol.potential[0] - 2.0 * exact / q).abs() < 1.0e-13);
        let g = dd.condense_response_matrix().unwrap();
        assert!((g[(0, 0)] - (-(1.0 - 1.0 / eps) / r)).abs() < 1.0e-13);
    }

    #[test]
    fn ddcosmo_dense_and_iter() {
        let (pos, z, q) = water_geom();
        for scaling in [DdCosmoDielectric::Standard, DdCosmoDielectric::TbliteScaled] {
            let settings = DdCosmoSettings::from_solvent("water", CavityRadii::pyscf_default())
                .unwrap()
                .with_dielectric_scaling(scaling)
                .with_tolerance(1.0e-12)
                .unwrap();
            let dd = settings.prepare(&pos, &z).unwrap();
            let mut ws = dd.workspace();
            let sol = dd.solve_point_charges(&q, None, None, &mut ws).unwrap();
            let g = dd.condense_response_matrix().unwrap();

            for i in 0..3 {
                for j in 0..i {
                    assert!((g[(i, j)] - g[(j, i)]).abs() < 1.0e-14);
                }
            }

            let qv = nalgebra::DVector::from_column_slice(&q);
            let pot_dense = &g * &qv;
            let e_dense = 0.5 * qv.dot(&pot_dense);
            assert!(
                (e_dense - sol.energy).abs() < 1.0e-11,
                "{scaling:?}: e_dense={e_dense} vs iter={}",
                sol.energy
            );
            for a in 0..3 {
                assert!(
                    (pot_dense[a] - sol.potential[a]).abs() < 1.0e-11,
                    "{scaling:?} atom {a}: dense={} iter={}",
                    pot_dense[a],
                    sol.potential[a]
                );
            }
        }
    }

    #[test]
    fn ddcosmo_gradient_and_mixed() {
        // Asymmetric 3-atom geometry with triple-sphere overlap (fi > 1) and all axes active.
        let pos = vec![
            [0.05, -0.03, 0.12],
            [0.14, 1.43, -0.96],
            [-0.18, -1.39, -0.91],
        ];
        let z = vec![8, 1, 1];
        let q = vec![-0.78, 0.43, 0.35];
        for eta in [0.1, 2.0] {
            let settings = DdCosmoSettings::new(78.3553, CavityRadii::pyscf_default())
                .unwrap()
                .with_lmax(4)
                .unwrap()
                .with_angular_points(110)
                .unwrap()
                .with_eta(eta)
                .unwrap()
                .with_tolerance(1.0e-13)
                .unwrap();
            let dd = settings.prepare(&pos, &z).unwrap();
            let mut ws = dd.workspace();
            let sol = dd.solve_point_charges(&q, None, None, &mut ws).unwrap();
            let grad = dd
                .point_charge_gradient(&q, &sol.phi, &sol.sigma, &sol.adjoint, &mut ws)
                .unwrap();
            let mixed = dd.point_charge_mixed_geometry_response(&q).unwrap();

            // Translational invariance of analytic gradient.
            for axis in 0..3 {
                let sum: f64 = grad.iter().map(|g| g[axis]).sum();
                assert!(sum.abs() < 1.0e-10, "eta={eta} axis={axis} sum={sum}");
            }

            let h = 1.0e-5;
            for b in 0..3 {
                for alpha in 0..3 {
                    let mut p_plus = pos.clone();
                    let mut p_minus = pos.clone();
                    p_plus[b][alpha] += h;
                    p_minus[b][alpha] -= h;
                    let ddp = settings.prepare(&p_plus, &z).unwrap();
                    let ddm = settings.prepare(&p_minus, &z).unwrap();
                    let mut wsp = ddp.workspace();
                    let mut wsm = ddm.workspace();
                    let sp = ddp.solve_point_charges(&q, None, None, &mut wsp).unwrap();
                    let sm = ddm.solve_point_charges(&q, None, None, &mut wsm).unwrap();
                    let fd_g = (sp.energy - sm.energy) / (2.0 * h);
                    assert!(
                        (grad[b][alpha] - fd_g).abs() < 1.0e-8,
                        "eta={eta} grad ({b},{alpha}): analytic={} fd={fd_g}",
                        grad[b][alpha]
                    );
                    for a in 0..3 {
                        let fd_m = (sp.potential[a] - sm.potential[a]) / (2.0 * h);
                        assert!(
                            (mixed[(3 * b + alpha, a)] - fd_m).abs() < 1.0e-8,
                            "eta={eta} mixed ({b},{alpha},{a}): analytic={} fd={fd_m}",
                            mixed[(3 * b + alpha, a)]
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn spatial_neighbors_exact() {
        // 48 atoms (> 32 threshold) to exercise spatial hash binning vs brute-force O(N^2).
        let mut pos = Vec::new();
        let mut radii = Vec::new();
        for ix in 0..4 {
            for iy in 0..4 {
                for iz in 0..3 {
                    pos.push([
                        ix as f64 * 2.4 + 0.1 * iy as f64,
                        iy as f64 * 2.5 - 0.05 * iz as f64,
                        iz as f64 * 2.3 + 0.07 * ix as f64,
                    ]);
                    radii.push(1.8 + 0.3 * ((ix + iy + iz) % 3) as f64);
                }
            }
        }
        let (inl, nl) = build_spatial_overlap_neighbors(&pos, &radii);
        let nat = pos.len();
        for i in 0..nat {
            let mut expected = Vec::new();
            for j in 0..nat {
                if i == j {
                    continue;
                }
                let dx = pos[i][0] - pos[j][0];
                let dy = pos[i][1] - pos[j][1];
                let dz = pos[i][2] - pos[j][2];
                let rsum = radii[i] + radii[j];
                if dx * dx + dy * dy + dz * dz <= rsum * rsum {
                    expected.push(j);
                }
            }
            assert_eq!(&nl[inl[i]..inl[i + 1]], expected.as_slice());
        }
    }
}
