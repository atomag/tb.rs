//! # C-PCM (Conductor-like Polarizable Continuum Model)
//!
//! C-PCM treats the solvent as a dielectric continuum with a ddCOSMO cavity
//! discretization and solver backend.
//!
//! Reference: `tblite/src/tblite/solvation/cpcm.f90`

use crate::container::{ContainerCache, InteractionResults, InteractionType};
use crate::context::Context;
use crate::scf::info::PotentialInfo;
use crate::scf::potential::ScfPotentialScratch;
use crate::solvation::cpcm_dd::{DomainDecomposition, DomainDecompositionInput};
use crate::solvation::data::get_vdw_rad_cosmo;
use crate::solvation::lebedev::{LebedevOrder, GRID_SIZE};
use crate::solvation::{SolvationModel, SolvationModelType, SolvationState, Solvent};
use crate::electronic::ElectronicState;
use mctc::env::{Error, Real, Result};
use mctc::io::Structure;
use ndarray::{Array1, Array2};

const ALPHA_ALPB: Real = 0.571_412;
const CPCM_DIIS_MAX: usize = 25;
const SQRT_4PI: Real = 3.544_907_701_811_031_8;

/// Input for CPCM solvation.
///
/// Mirrors upstream `cpcm_input` from `tblite/src/tblite/solvation/cpcm.f90`.
#[derive(Debug, Clone)]
pub struct CpcmInput {
    /// Solvent for parameter selection and reporting.
    pub solvent: Solvent,
    /// Dielectric constant.
    pub dielectric_const: Real,
    /// Number of grid points for each atom.
    pub nang: usize,
    /// Scaling of van-der-Waals radii.
    pub rscale: Real,
    /// Accuracy for iterative solver.
    pub conv: Real,
    /// Regularization parameter.
    pub eta: Real,
    /// Maximum angular momentum of basis functions.
    pub lmax: usize,
    /// Van-der-Waals radii for all species.
    pub rvdw: Option<Array1<Real>>,
}

impl CpcmInput {
    pub fn new(solvent: Solvent) -> Self {
        Self {
            dielectric_const: solvent.epsilon,
            solvent,
            nang: GRID_SIZE[5],
            rscale: 1.0,
            conv: 1.0e-8,
            eta: 2.0,
            lmax: 6,
            rvdw: None,
        }
    }
}

fn lebedev_order_from_nang(nang: usize) -> Result<LebedevOrder> {
    let mut best_index = 0usize;
    let mut best_delta = usize::MAX;
    for (index, npoints) in GRID_SIZE.iter().copied().enumerate() {
        let delta = nang.abs_diff(npoints);
        if delta < best_delta {
            best_delta = delta;
            best_index = index;
        }
    }
    LebedevOrder::from_grid_index(best_index + 1)
        .map_err(|msg| Error::InvalidInput(format!("Unsupported CPCM Lebedev grid: {msg}")))
}

/// C-PCM model parameters
#[derive(Debug, Clone)]
pub struct CpcmParameters {
    /// Solvent properties
    pub solvent: Solvent,
    /// Probe radius (A)
    pub probe_radius: Real,
    /// Dielectric constant of solvent
    pub epsilon: Real,
    /// Refractive index of solvent
    pub n: Real,
    /// Grid order for surface discretization
    pub grid_order: usize,
    /// Convergence tolerance for the ddCOSMO solver
    pub tolerance: Real,
    /// Maximum iterations for the ddCOSMO solver
    pub max_iter: usize,
    /// Width of switching function (A)
    pub switching_width: Real,
    /// Scaling of van-der-Waals radii.
    pub radius_scaling: Real,
    /// Maximum angular momentum of basis functions.
    pub lmax: usize,
    /// Optional van-der-Waals radii indexed by atomic number.
    pub rvdw: Option<Array1<Real>>,
}

impl CpcmParameters {
    /// Create new C-PCM parameters
    pub fn new(solvent: Solvent) -> Self {
        let epsilon = solvent.epsilon;
        let n = solvent.n;
        Self {
            solvent,
            probe_radius: 1.4,
            epsilon,
            n,
            grid_order: 13,
            tolerance: 1e-8,
            max_iter: 1000,
            switching_width: 2.0,
            radius_scaling: 1.0,
            lmax: 6,
            rvdw: None,
        }
    }
}

/// C-PCM solvation model
#[derive(Debug, Clone)]
pub struct CpcmModel {
    /// Model parameters
    pub parameters: CpcmParameters,
}

/// Cached ddCOSMO runtime intermediates for the active CPCM state.
#[derive(Debug, Clone)]
pub struct CpcmRuntimeCache {
    pub dd: DomainDecomposition,
    pub phi: Array1<Real>,
    pub psi: Array2<Real>,
    pub sigma: Array2<Real>,
    pub adjoint: Array2<Real>,
    pub jmat: Array2<Real>,
    pub surface_areas: Array1<Real>,
    pub energy_elec: Option<Real>,
    pub state_ready: bool,
}

impl CpcmModel {
    /// Create new C-PCM model
    pub fn new(solvent: Solvent) -> Self {
        Self {
            parameters: CpcmParameters::new(solvent),
        }
    }

    /// Create a C-PCM model from the mirrored upstream input type.
    pub fn from_input(input: CpcmInput) -> Result<Self> {
        let mut model = Self::new(input.solvent.clone());
        model.parameters.epsilon = input.dielectric_const;
        model.parameters.tolerance = input.conv;
        model.parameters.switching_width = input.eta;
        model.parameters.grid_order = lebedev_order_from_nang(input.nang)?.max_angular_momentum();
        model.parameters.radius_scaling = input.rscale;
        model.parameters.lmax = input.lmax;
        model.parameters.rvdw = input.rvdw;
        Ok(model)
    }

    /// Initialize Born radii calculator from structure
    pub fn initialize_born(&mut self, structure: &Structure) -> Result<()> {
        let cfg = self.translated_config()?;
        let _ = self.cavity_radii(structure, cfg.rscale)?;
        Ok(())
    }

    fn translated_config(&self) -> Result<CpcmInput> {
        let order = self.requested_lebedev_order()?;
        Ok(CpcmInput {
            solvent: self.parameters.solvent.clone(),
            dielectric_const: self.parameters.epsilon,
            nang: order.npoints(),
            rscale: self.parameters.radius_scaling,
            conv: self.parameters.tolerance,
            eta: self.parameters.switching_width,
            lmax: self.parameters.lmax,
            rvdw: self.parameters.rvdw.clone(),
        })
    }

    fn dd_keps(&self) -> Real {
        let cfg = self
            .translated_config()
            .expect("translated CPCM config should be valid");
        -0.5 * (1.0 / cfg.dielectric_const - 1.0) / (1.0 + ALPHA_ALPB)
    }

    fn cavity_radii(&self, structure: &Structure, rscale: Real) -> Result<Array1<Real>> {
        let mut radii = Array1::zeros(structure.natoms);
        for (iat, element) in structure.elements.iter().enumerate() {
            let atomic_number = element.atomic_number() as usize;
            let radius = if let Some(ref rvdw) = self.parameters.rvdw {
                rvdw.get(atomic_number.saturating_sub(1))
                    .copied()
                    .unwrap_or(-1.0)
            } else {
                get_vdw_rad_cosmo(atomic_number)
            };
            if radius <= 0.0 {
                return Err(Error::InvalidInput(format!(
                    "Missing CPCM COSMO radius for element {}",
                    element.symbol()
                )));
            }
            radii[iat] = rscale * radius;
        }
        Ok(radii)
    }

    fn requested_lebedev_order(&self) -> Result<LebedevOrder> {
        match self.parameters.grid_order {
            3 => Ok(LebedevOrder::Order3),
            5 => Ok(LebedevOrder::Order5),
            7 => Ok(LebedevOrder::Order7),
            9 => Ok(LebedevOrder::Order9),
            11 => Ok(LebedevOrder::Order11),
            13 => Ok(LebedevOrder::Order13),
            15 => Ok(LebedevOrder::Order15),
            17 => Ok(LebedevOrder::Order17),
            23 => Ok(LebedevOrder::Order23),
            29 => Ok(LebedevOrder::Order29),
            35 => Ok(LebedevOrder::Order35),
            41 => Ok(LebedevOrder::Order41),
            47 => Ok(LebedevOrder::Order47),
            53 => Ok(LebedevOrder::Order53),
            59 => Ok(LebedevOrder::Order59),
            65 => Ok(LebedevOrder::Order65),
            71 => Ok(LebedevOrder::Order71),
            77 => Ok(LebedevOrder::Order77),
            other => Err(Error::InvalidInput(format!(
                "Unsupported CPCM Lebedev order: {other} (translated support currently stops at 77)"
            ))),
        }
    }

    fn lebedev_order(&self) -> Result<LebedevOrder> {
        let cfg = self.translated_config()?;
        let mut best_index = 0usize;
        let mut best_delta = usize::MAX;
        for (index, npoints) in GRID_SIZE.iter().copied().enumerate() {
            let delta = cfg.nang.abs_diff(npoints);
            if delta < best_delta {
                best_delta = delta;
                best_index = index;
            }
        }
        LebedevOrder::from_grid_index(best_index + 1)
            .map_err(|msg| Error::InvalidInput(format!("Unsupported CPCM Lebedev grid: {msg}")))
    }

    fn structure_xyz(structure: &Structure) -> Array2<Real> {
        let mut xyz = Array2::zeros((3, structure.natoms));
        for atom in 0..structure.natoms {
            xyz[[0, atom]] = structure.positions[atom].x;
            xyz[[1, atom]] = structure.positions[atom].y;
            xyz[[2, atom]] = structure.positions[atom].z;
        }
        xyz
    }

    fn build_dd_domain(&self, structure: &Structure) -> Result<DomainDecomposition> {
        let cfg = self.translated_config()?;
        let input = DomainDecompositionInput {
            lmax: cfg.lmax,
            conv: cfg.conv,
            eta: cfg.eta,
        };
        let mut dd = DomainDecomposition::from_lebedev(
            input,
            self.cavity_radii(structure, cfg.rscale)?,
            self.lebedev_order()?,
        )?;
        dd.update_geometry(&Self::structure_xyz(structure))?;
        Ok(dd)
    }

    fn get_coulomb_matrix(
        xyz: &Array2<Real>,
        ccav: &Array2<Real>,
        jmat: &mut Array2<Real>,
    ) -> Result<()> {
        if xyz.nrows() != 3 || ccav.nrows() != 3 {
            return Err(Error::InvalidInput(
                "CPCM Coulomb coordinates must have shape (3, n)".to_string(),
            ));
        }
        if jmat.dim() != (ccav.ncols(), xyz.ncols()) {
            return Err(Error::InvalidInput(format!(
                "CPCM Coulomb matrix dimension mismatch: jmat={:?} expected=({}, {})",
                jmat.dim(),
                ccav.ncols(),
                xyz.ncols()
            )));
        }

        jmat.fill(0.0);
        for ic in 0..ccav.ncols() {
            for atom in 0..xyz.ncols() {
                let dx = ccav[[0, ic]] - xyz[[0, atom]];
                let dy = ccav[[1, ic]] - xyz[[1, atom]];
                let dz = ccav[[2, ic]] - xyz[[2, atom]];
                let d2 = dx * dx + dy * dy + dz * dz;
                jmat[[ic, atom]] = 1.0 / d2.sqrt();
            }
        }
        Ok(())
    }

    fn build_coulomb_matrix(dd: &DomainDecomposition) -> Result<Array2<Real>> {
        let mut jmat = Array2::zeros((dd.ncav, dd.nat));
        Self::get_coulomb_matrix(&dd.xyz, &dd.ccav, &mut jmat)?;
        Ok(jmat)
    }

    fn get_psi(charge: &Array1<Real>, psi: &mut Array2<Real>) -> Result<()> {
        if psi.nrows() == 0 || psi.ncols() != charge.len() {
            return Err(Error::InvalidInput(format!(
                "CPCM psi dimension mismatch: psi={:?} charge={}",
                psi.dim(),
                charge.len()
            )));
        }

        psi.fill(0.0);
        for atom in 0..charge.len() {
            psi[[0, atom]] = SQRT_4PI * charge[atom];
        }
        Ok(())
    }

    fn dd_psi(&self, charges: &Array1<Real>, natoms: usize, nylm: usize) -> Result<Array2<Real>> {
        let mut psi = Array2::zeros((nylm, natoms));
        Self::get_psi(charges, &mut psi)?;
        Ok(psi)
    }

    fn get_phi(charge: &Array1<Real>, jmat: &Array2<Real>, phi: &mut Array1<Real>) -> Result<()> {
        if jmat.ncols() != charge.len() || phi.len() != jmat.nrows() {
            return Err(Error::InvalidInput(format!(
                "CPCM phi dimension mismatch: jmat={:?} charge={} phi={}",
                jmat.dim(),
                charge.len(),
                phi.len()
            )));
        }

        phi.fill(0.0);
        for ic in 0..jmat.nrows() {
            for atom in 0..jmat.ncols() {
                phi[ic] += jmat[[ic, atom]] * charge[atom];
            }
        }
        Ok(())
    }

    fn dd_surface_areas(dd: &DomainDecomposition) -> Array1<Real> {
        let mut surface_areas = Array1::zeros(dd.nat);
        for atom in 0..dd.nat {
            let radius2 = dd.rvdw[atom] * dd.rvdw[atom];
            let mut area = 0.0;
            for grid in 0..dd.ngrid {
                area += dd.w[grid] * dd.ui[[grid, atom]] * radius2;
            }
            surface_areas[atom] = area;
        }
        surface_areas
    }

    fn solve_direct(
        &self,
        dd: &DomainDecomposition,
        phi: &Array1<Real>,
        sigma: Option<&Array2<Real>>,
    ) -> Result<Array2<Real>> {
        let direct_state = dd.direct_state_from_phi(phi)?;
        let direct = dd.solve_cosmo_direct_diis(
            &direct_state.rhs,
            sigma.cloned(),
            self.parameters.max_iter,
            self.parameters.tolerance,
            CPCM_DIIS_MAX,
        )?;
        if !direct.converged {
            return Err(Error::Numerical(format!(
                "ddCOSMO direct solver did not converge after {} iterations (residual {:.3e})",
                direct.iterations, direct.residual
            )));
        }
        Ok(direct.sigma)
    }

    fn solve_adjoint(
        &self,
        dd: &DomainDecomposition,
        psi: &Array2<Real>,
        sigma: Option<&Array2<Real>>,
        tol: Real,
    ) -> Result<Array2<Real>> {
        let adjoint = dd.solve_cosmo_adjoint_diis(
            psi,
            sigma.cloned(),
            self.parameters.max_iter,
            tol,
            CPCM_DIIS_MAX,
        )?;
        if !adjoint.converged {
            return Err(Error::Numerical(format!(
                "ddCOSMO adjoint solver did not converge after {} iterations (residual {:.3e})",
                adjoint.iterations, adjoint.residual
            )));
        }
        Ok(adjoint.sigma)
    }

    fn dd_runtime_cache(
        &self,
        structure: &Structure,
        charges: &Array1<Real>,
    ) -> Result<CpcmRuntimeCache> {
        let dd = self.build_dd_domain(structure)?;
        let jmat = Self::build_coulomb_matrix(&dd)?;
        let mut phi = Array1::zeros(dd.ncav);
        Self::get_phi(charges, &jmat, &mut phi)?;
        let psi = self.dd_psi(charges, structure.natoms, dd.nylm)?;
        let sigma = self.solve_direct(&dd, &phi, None)?;
        let adjoint = self.solve_adjoint(&dd, &psi, None, self.parameters.tolerance)?;
        let surface_areas = Self::dd_surface_areas(&dd);
        let mut cache = CpcmRuntimeCache {
            dd,
            phi,
            psi,
            sigma,
            adjoint,
            jmat,
            surface_areas,
            energy_elec: None,
            state_ready: false,
        };
        cache.energy_elec = Some(self.dd_energy(&cache));
        cache.state_ready = true;
        self.debug_cache("model", charges, &cache);
        Ok(cache)
    }

    fn initialize_interaction_cache(&self, structure: &Structure) -> Result<CpcmRuntimeCache> {
        let dd = self.build_dd_domain(structure)?;
        let jmat = Self::build_coulomb_matrix(&dd)?;
        let phi = Array1::zeros(dd.ncav);
        let psi = Array2::zeros((dd.nylm, dd.nat));
        let sigma = Array2::zeros((0, 0));
        let adjoint = Array2::zeros((0, 0));
        let surface_areas = Self::dd_surface_areas(&dd);

        Ok(CpcmRuntimeCache {
            dd,
            phi,
            psi,
            sigma,
            adjoint,
            jmat,
            surface_areas,
            energy_elec: None,
            state_ready: false,
        })
    }

    fn dd_energy(&self, cache: &CpcmRuntimeCache) -> Real {
        self.dd_keps() * (&cache.sigma * &cache.psi).sum()
    }

    fn wavefunction_charges<'a>(
        &self,
        structure: &Structure,
        wavefunction: &'a ElectronicState,
    ) -> crate::error::Result<&'a Array1<Real>> {
        let charges = wavefunction.qat.first().ok_or_else(|| {
            crate::error::Error::InvalidInput(
                "CPCM interaction requires atomic charges in the wavefunction".into(),
            )
        })?;
        if charges.len() != structure.natoms {
            return Err(crate::error::Error::InvalidInput(format!(
                "CPCM interaction charge dimension mismatch: charges={} natoms={}",
                charges.len(),
                structure.natoms
            )));
        }
        Ok(charges)
    }

    fn interaction_cache<'a>(
        &self,
        cache: &'a mut ContainerCache,
    ) -> crate::error::Result<&'a mut CpcmRuntimeCache> {
        cache
            .raw
            .as_deref_mut()
            .and_then(|raw| raw.downcast_mut::<CpcmRuntimeCache>())
            .ok_or_else(|| {
                crate::error::Error::InvalidInput(
                    "CPCM interaction cache is not initialized; call update() first".into(),
                )
            })
    }

    fn prepared_interaction_cache<'a>(
        &self,
        cache: &'a mut ContainerCache,
    ) -> crate::error::Result<&'a mut CpcmRuntimeCache> {
        let cache = self.interaction_cache(cache)?;
        if !cache.state_ready {
            return Err(crate::error::Error::InvalidInput(
                "CPCM interaction cache has no prepared SCF state; call get_potential() first"
                    .into(),
            ));
        }
        Ok(cache)
    }

    fn prepare_cache_from_charges(
        &self,
        charges: &Array1<Real>,
        cache: &mut CpcmRuntimeCache,
    ) -> Result<()> {
        Self::get_phi(charges, &cache.jmat, &mut cache.phi)?;
        cache.psi = self.dd_psi(charges, cache.dd.nat, cache.dd.nylm)?;
        let sigma_guess = if cache.sigma.dim() == (cache.dd.nylm, cache.dd.nat) {
            Some(&cache.sigma)
        } else {
            None
        };
        cache.sigma = self.solve_direct(&cache.dd, &cache.phi, sigma_guess)?;
        let adjoint_guess = if cache.adjoint.dim() == (cache.dd.nylm, cache.dd.nat) {
            Some(&cache.adjoint)
        } else {
            None
        };
        cache.adjoint = self.solve_adjoint(
            &cache.dd,
            &cache.psi,
            adjoint_guess,
            self.parameters.tolerance,
        )?;
        cache.energy_elec = Some(self.dd_energy(cache));
        cache.state_ready = true;
        self.debug_cache("interaction", charges, cache);
        Ok(())
    }

    fn debug_cache(&self, label: &str, charges: &Array1<Real>, cache: &CpcmRuntimeCache) {
        let debug_summary = diagnostic_env_var!("TB_DEBUG_CPCM").is_ok();
        let debug_full = diagnostic_env_var!("TB_DEBUG_CPCM_FULL").is_ok();
        if !debug_summary && !debug_full {
            return;
        }

        let zeta = cache.dd.get_zeta(self.dd_keps(), &cache.adjoint).ok();
        let vat = self.atom_potential_from_cache(cache).ok();
        let phi_norm = cache
            .phi
            .iter()
            .map(|value| value * value)
            .sum::<Real>()
            .sqrt();
        let psi_norm = cache
            .psi
            .iter()
            .map(|value| value * value)
            .sum::<Real>()
            .sqrt();
        let sigma_norm = cache
            .sigma
            .iter()
            .map(|value| value * value)
            .sum::<Real>()
            .sqrt();
        let adjoint_norm = cache
            .adjoint
            .iter()
            .map(|value| value * value)
            .sum::<Real>()
            .sqrt();
        let zeta_norm = zeta
            .as_ref()
            .map(|values| {
                values
                    .iter()
                    .map(|value| value * value)
                    .sum::<Real>()
                    .sqrt()
            })
            .unwrap_or(0.0);
        let vat_norm = vat
            .as_ref()
            .map(|values| {
                values
                    .iter()
                    .map(|value| value * value)
                    .sum::<Real>()
                    .sqrt()
            })
            .unwrap_or(0.0);
        let sigma0 = if cache.sigma.nrows() > 0 {
            cache.sigma.row(0).to_owned()
        } else {
            Array1::zeros(cache.dd.nat)
        };
        let sigma0_norm = sigma0
            .iter()
            .map(|value| value * value)
            .sum::<Real>()
            .sqrt();
        let q_norm = charges
            .iter()
            .map(|value| value * value)
            .sum::<Real>()
            .sqrt();
        let energy = cache.energy_elec.unwrap_or_else(|| self.dd_energy(cache));

        eprintln!(
            "DBG_CPCM label={} nat={} ncav={} ngrid={} nylm={} keps={:.16e} q_norm={:.16e} phi_norm={:.16e} psi_norm={:.16e} sigma_norm={:.16e} adjoint_norm={:.16e} zeta_norm={:.16e} sigma0_norm={:.16e} vat_norm={:.16e} energy={:.16e}",
            label,
            cache.dd.nat,
            cache.dd.ncav,
            cache.dd.ngrid,
            cache.dd.nylm,
            self.dd_keps(),
            q_norm,
            phi_norm,
            psi_norm,
            sigma_norm,
            adjoint_norm,
            zeta_norm,
            sigma0_norm,
            vat_norm,
            energy
        );

        if debug_full {
            for (iat, charge) in charges.iter().enumerate() {
                let sigma0_i = sigma0.get(iat).copied().unwrap_or(0.0);
                let vat_i = vat
                    .as_ref()
                    .and_then(|values| values.get(iat))
                    .copied()
                    .unwrap_or(0.0);
                eprintln!(
                    "DBG_CPCM_ATOM label={} atom={} q={:.16e} sigma0={:.16e} vat={:.16e}",
                    label, iat, charge, sigma0_i, vat_i
                );
            }
            for (ic, phi) in cache.phi.iter().enumerate() {
                eprintln!("DBG_CPCM_PHI label={} ic={} val={:.16e}", label, ic, phi);
            }
            for atom in 0..cache.psi.ncols() {
                for ilm in 0..cache.psi.nrows() {
                    eprintln!(
                        "DBG_CPCM_PSI label={} ilm={} atom={} val={:.16e}",
                        label,
                        ilm,
                        atom,
                        cache.psi[[ilm, atom]]
                    );
                    eprintln!(
                        "DBG_CPCM_SIGMA label={} ilm={} atom={} val={:.16e}",
                        label,
                        ilm,
                        atom,
                        cache.sigma[[ilm, atom]]
                    );
                    eprintln!(
                        "DBG_CPCM_ADJOINT label={} ilm={} atom={} val={:.16e}",
                        label,
                        ilm,
                        atom,
                        cache.adjoint[[ilm, atom]]
                    );
                }
            }
            for ic in 0..cache.jmat.nrows() {
                for atom in 0..cache.jmat.ncols() {
                    eprintln!(
                        "DBG_CPCM_JMAT label={} ic={} atom={} val={:.16e}",
                        label,
                        ic,
                        atom,
                        cache.jmat[[ic, atom]]
                    );
                }
            }
            if let Some(zeta) = &zeta {
                for (ic, value) in zeta.iter().enumerate() {
                    eprintln!("DBG_CPCM_ZETA label={} ic={} val={:.16e}", label, ic, value);
                }
            }
            if let Some(vat) = &vat {
                for (iat, value) in vat.iter().enumerate() {
                    eprintln!(
                        "DBG_CPCM_VAT label={} atom={} val={:.16e}",
                        label, iat, value
                    );
                }
            }
        }
    }

    #[cfg(test)]
    fn switching_function(r: Real, r_inner: Real, r_outer: Real) -> Real {
        let width = r_outer - r_inner;
        if width <= 0.0 {
            return 0.0;
        }
        if r <= r_inner {
            0.0
        } else if r >= r_outer {
            1.0
        } else {
            let x = (r - r_inner) / width;
            x.powi(3) * (10.0 - 15.0 * x + 6.0 * x.powi(2))
        }
    }

    #[cfg(test)]
    fn cavity_function(r: Real, born_radius: Real, probe_radius: Real, width: Real) -> Real {
        if r <= born_radius {
            1.0
        } else if r >= born_radius + probe_radius {
            0.0
        } else {
            let r_inner = born_radius;
            let r_outer = born_radius + width;
            1.0 - Self::switching_function(r, r_inner, r_outer)
        }
    }

    #[cfg(test)]
    fn gaussian_surface(r: Real, center: Real, sigma: Real) -> Real {
        let x = (r - center) / sigma;
        (-0.5 * x * x).exp() / (sigma * (2.0 * std::f64::consts::PI).sqrt())
    }

    fn populate_state(
        &self,
        structure: &Structure,
        charges: &Array1<Real>,
        state: &mut SolvationState,
    ) -> Result<()> {
        let cache = self.dd_runtime_cache(structure, charges)?;

        state.born_radii = cache.dd.rvdw.clone();
        state.surface_areas = cache.surface_areas.clone();
        state.energy_elec = cache.energy_elec.unwrap_or_else(|| self.dd_energy(&cache));
        state.energy = state.energy_elec;
        state.cpcm_cache = Some(cache);

        Ok(())
    }

    fn efld(
        nsrc: usize,
        src: &Array1<Real>,
        csrc: &Array2<Real>,
        ntrg: usize,
        ctrg: &Array2<Real>,
        ef: &mut Array2<Real>,
    ) -> Result<()> {
        if csrc.nrows() != 3 || ctrg.nrows() != 3 || ef.nrows() != 3 {
            return Err(Error::InvalidInput(
                "electric-field coordinates must have shape (3, n)".to_string(),
            ));
        }
        if src.len() < nsrc || csrc.ncols() < nsrc || ctrg.ncols() < ntrg || ef.ncols() < ntrg {
            return Err(Error::InvalidInput(format!(
                "electric-field dimension mismatch: nsrc={nsrc} src={} csrc={:?} ntrg={ntrg} ctrg={:?} ef={:?}",
                src.len(),
                csrc.dim(),
                ctrg.dim(),
                ef.dim()
            )));
        }

        ef.fill(0.0);
        for trg in 0..ntrg {
            for source in 0..nsrc {
                let dx = ctrg[[0, trg]] - csrc[[0, source]];
                let dy = ctrg[[1, trg]] - csrc[[1, source]];
                let dz = ctrg[[2, trg]] - csrc[[2, source]];
                let r2 = dx * dx + dy * dy + dz * dz;
                let rr = r2.sqrt();
                let f = src[source] / (r2 * rr);
                ef[[0, trg]] += f * dx;
                ef[[1, trg]] += f * dy;
                ef[[2, trg]] += f * dz;
            }
        }
        Ok(())
    }

    fn electric_field(
        &self,
        src: &Array1<Real>,
        csrc: &Array2<Real>,
        ctrg: &Array2<Real>,
    ) -> Result<Array2<Real>> {
        let mut ef = Array2::zeros((3, ctrg.ncols()));
        Self::efld(src.len(), src, csrc, ctrg.ncols(), ctrg, &mut ef)?;
        Ok(ef)
    }

    fn atom_potential_from_cache(&self, cache: &CpcmRuntimeCache) -> Result<Array1<Real>> {
        let zeta = cache.dd.get_zeta(self.dd_keps(), &cache.adjoint)?;
        let mut potential = -cache.jmat.t().dot(&zeta);
        for atom in 0..cache.dd.nat {
            potential[atom] += self.dd_keps() * SQRT_4PI * cache.sigma[[0, atom]];
        }
        Ok(potential)
    }

    fn cpcm_energy_gradient(
        &self,
        charges: &Array1<Real>,
        cache: &CpcmRuntimeCache,
    ) -> Result<Array2<Real>> {
        let keps = self.dd_keps();
        let expected_adjoint = (cache.dd.nylm, cache.dd.nat);
        if cache.adjoint.dim() != expected_adjoint {
            return Err(Error::InvalidInput(format!(
                "CPCM cache adjoint dimension mismatch: adjoint={:?} expected={:?}",
                cache.adjoint.dim(),
                expected_adjoint
            )));
        }
        let adjoint = &cache.adjoint;
        let mut gx = cache
            .dd
            .get_deriv(keps, &cache.phi, &cache.sigma, adjoint)?;
        let zeta = cache.dd.get_zeta(keps, adjoint)?;
        let ef_cavity = self.electric_field(charges, &cache.dd.xyz, &cache.dd.ccav)?;
        let ef_nuclei = self.electric_field(&zeta, &cache.dd.ccav, &cache.dd.xyz)?;

        let mut cavity_idx = 0usize;
        for atom in 0..cache.dd.nat {
            for grid in 0..cache.dd.ngrid {
                if cache.dd.ui[[grid, atom]] > 0.0 {
                    for axis in 0..3 {
                        gx[[axis, atom]] += zeta[cavity_idx] * ef_cavity[[axis, cavity_idx]];
                    }
                    cavity_idx += 1;
                }
            }
        }
        debug_assert_eq!(cavity_idx, cache.dd.ncav);

        for atom in 0..cache.dd.nat {
            for axis in 0..3 {
                gx[[axis, atom]] += ef_nuclei[[axis, atom]] * charges[atom];
            }
        }

        let mut gradient = Array2::zeros((cache.dd.nat, 3));
        for atom in 0..cache.dd.nat {
            for axis in 0..3 {
                gradient[[atom, axis]] = gx[[axis, atom]];
            }
        }

        Ok(gradient)
    }
}

impl SolvationModel for CpcmModel {
    fn variable_info(&self) -> PotentialInfo {
        PotentialInfo::atom_resolved()
    }

    fn model_type(&self) -> SolvationModelType {
        SolvationModelType::Cpcm
    }

    fn solvent(&self) -> &Solvent {
        &self.parameters.solvent
    }

    fn calculate(&self, structure: &Structure, charges: &Array1<Real>) -> Result<SolvationState> {
        let mut state = SolvationState::new(structure.natoms, self.parameters.solvent.clone());
        self.populate_state(structure, charges, &mut state)?;
        Ok(state)
    }

    fn atom_potential(
        &self,
        structure: &Structure,
        charges: &Array1<Real>,
        state: Option<&SolvationState>,
    ) -> Result<Option<Array1<Real>>> {
        if let Some(cache) = state.and_then(|state| state.cpcm_cache.as_ref()) {
            return Ok(Some(self.atom_potential_from_cache(cache)?));
        }
        let cache = self.dd_runtime_cache(structure, charges)?;
        Ok(Some(self.atom_potential_from_cache(&cache)?))
    }

    fn gradient(
        &self,
        structure: &Structure,
        charges: &Array1<Real>,
        _charge_derivs: Option<&Array2<Real>>,
    ) -> Result<Array2<Real>> {
        let state = self.calculate(structure, charges)?;
        self.gradient_from_state(structure, charges, &state, None)
    }

    fn gradient_from_state(
        &self,
        structure: &Structure,
        charges: &Array1<Real>,
        state: &SolvationState,
        _charge_derivs: Option<&Array2<Real>>,
    ) -> Result<Array2<Real>> {
        if let Some(cache) = state.cpcm_cache.as_ref() {
            return self.cpcm_energy_gradient(charges, cache);
        }
        let cache = self.dd_runtime_cache(structure, charges)?;
        self.cpcm_energy_gradient(charges, &cache)
    }
}

impl InteractionType for CpcmModel {
    fn label(&self) -> &'static str {
        "cpcm reaction field model"
    }

    fn variable_info(&self) -> PotentialInfo {
        PotentialInfo::atom_resolved()
    }

    fn update(
        &self,
        structure: &Structure,
        cache: &mut ContainerCache,
    ) -> crate::error::Result<()> {
        cache.raw = Some(Box::new(self.initialize_interaction_cache(structure)?));
        Ok(())
    }

    fn get_energy(
        &self,
        _ctx: &Context,
        _structure: &Structure,
        cache: &mut ContainerCache,
        _wavefunction: &ElectronicState,
    ) -> crate::error::Result<Real> {
        let cache = self.prepared_interaction_cache(cache)?;
        Ok(cache.energy_elec.unwrap_or_else(|| self.dd_energy(cache)))
    }

    fn get_energy_energies(
        &self,
        _ctx: &Context,
        structure: &Structure,
        cache: &mut ContainerCache,
        _wavefunction: &ElectronicState,
    ) -> crate::error::Result<Array1<Real>> {
        let cache = self.prepared_interaction_cache(cache)?;
        let mut energies = Array1::zeros(structure.natoms);
        let keps = self.dd_keps();
        for atom in 0..structure
            .natoms
            .min(cache.psi.ncols())
            .min(cache.sigma.ncols())
        {
            let mut value = 0.0;
            for ilm in 0..cache.psi.nrows().min(cache.sigma.nrows()) {
                value += cache.sigma[[ilm, atom]] * cache.psi[[ilm, atom]];
            }
            energies[atom] = keps * value;
        }
        Ok(energies)
    }

    fn get_potential(
        &self,
        _ctx: &Context,
        structure: &Structure,
        cache: &mut ContainerCache,
        wavefunction: &ElectronicState,
        potential: &mut ScfPotentialScratch,
    ) -> crate::error::Result<()> {
        let charges = self.wavefunction_charges(structure, wavefunction)?;
        let cache = self.interaction_cache(cache)?;
        self.prepare_cache_from_charges(charges, cache)?;
        let vat = self.atom_potential_from_cache(cache)?;
        for (atom, value) in vat.iter().copied().enumerate().take(structure.natoms) {
            potential.vat[[atom, 0]] += value;
        }
        Ok(())
    }

    fn get_gradient(
        &self,
        _ctx: &Context,
        structure: &Structure,
        cache: &mut ContainerCache,
        wavefunction: &ElectronicState,
        gradient: &mut Array2<Real>,
        _sigma: &mut Array2<Real>,
    ) -> crate::error::Result<()> {
        let charges = self.wavefunction_charges(structure, wavefunction)?;
        let cache = self.prepared_interaction_cache(cache)?;
        *gradient += &self.cpcm_energy_gradient(charges, cache)?;
        Ok(())
    }

    fn get_results(
        &self,
        ctx: &Context,
        structure: &Structure,
        cache: &mut ContainerCache,
        wavefunction: &ElectronicState,
    ) -> crate::error::Result<InteractionResults> {
        let energy = self.get_energy(ctx, structure, cache, wavefunction)?;
        Ok(InteractionResults {
            label: Some(self.label().to_string()),
            energy: Some(energy),
            solvation_model: Some(self.model_type().name().to_string()),
            solvation_energy: Some(energy),
            solvation_energy_elec: Some(energy),
            solvation_energy_cds: Some(0.0),
            solvation_energy_cm5: Some(0.0),
            solvation_energy_shift: Some(0.0),
        })
    }
}

/// Create a new C-PCM solvation model.
///
/// Mirrors upstream `new_cpcm` from `tblite/src/tblite/solvation/cpcm.f90`.
pub fn new_cpcm(input: CpcmInput) -> Result<CpcmModel> {
    CpcmModel::from_input(input)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::container::ContainerCache;
    use crate::context::Context;
    use crate::electronic::ElectronicState;
    use mctc::io::{Element, PeriodicBoundary};
    use nalgebra::Point3;

    fn water_structure() -> Structure {
        Structure {
            natoms: 3,
            elements: vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
            positions: vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(0.96, 0.0, 0.0),
                Point3::new(-0.24, 0.93, 0.0),
            ],
            lattice: None,
            periodic: PeriodicBoundary::None,
            charges: None,
            total_charge: 0.0,
            num_unpaired: 0,
        }
    }

    fn diatomic_structure() -> Structure {
        Structure {
            natoms: 2,
            elements: vec![Element::Oxygen, Element::Hydrogen],
            positions: vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.0, 0.0, 0.0)],
            lattice: None,
            periodic: PeriodicBoundary::None,
            charges: None,
            total_charge: 0.0,
            num_unpaired: 0,
        }
    }

    fn wavefunction_with_charges(charges: Array1<Real>) -> ElectronicState {
        let mut wavefunction = ElectronicState::default();
        wavefunction.qat = vec![charges];
        wavefunction
    }

    #[test]
    fn test_cpcm_model_creation() {
        let model = CpcmModel::new(Solvent::water());
        assert_eq!(model.model_type(), SolvationModelType::Cpcm);
        assert_eq!(
            SolvationModel::variable_info(&model),
            PotentialInfo::atom_resolved()
        );
        assert_eq!(model.solvent().name, "Water");
        assert_eq!(model.parameters.grid_order, 13);
        assert_eq!(model.parameters.probe_radius, 1.4);
    }

    #[test]
    fn test_new_cpcm_mirrors_upstream_constructor_name() {
        let mut input = CpcmInput::new(Solvent::water());
        input.conv = 2.0e-9;
        input.rscale = 1.2;

        let model = new_cpcm(input).unwrap();

        assert_eq!(model.model_type(), SolvationModelType::Cpcm);
        assert_eq!(model.parameters.tolerance, 2.0e-9);
        assert_eq!(model.parameters.radius_scaling, 1.2);
    }

    #[test]
    fn test_get_coulomb_matrix_mirrors_upstream_helper_name() {
        let xyz: Array2<Real> =
            Array2::from_shape_vec((3, 2), vec![0.0, 2.0, 0.0, 0.0, 0.0, 0.0]).unwrap();
        let ccav: Array2<Real> =
            Array2::from_shape_vec((3, 3), vec![1.0, 2.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 3.0])
                .unwrap();
        let mut jmat: Array2<Real> = Array2::from_elem((3, 2), -1.0);

        CpcmModel::get_coulomb_matrix(&xyz, &ccav, &mut jmat).unwrap();

        assert!((jmat[[0, 0]] - 1.0).abs() < 1.0e-12);
        assert!((jmat[[0, 1]] - 1.0).abs() < 1.0e-12);
        assert!((jmat[[1, 0]] - (1.0 / 8.0_f64.sqrt())).abs() < 1.0e-12);
        assert!((jmat[[1, 1]] - 0.5).abs() < 1.0e-12);
        assert!((jmat[[2, 0]] - (1.0 / 3.0)).abs() < 1.0e-12);
        assert!((jmat[[2, 1]] - (1.0 / 13.0_f64.sqrt())).abs() < 1.0e-12);
    }

    #[test]
    fn test_get_psi_and_get_phi_mirror_upstream_helper_names() {
        let charges: Array1<Real> = Array1::from_vec(vec![-0.5, 0.25]);
        let jmat: Array2<Real> = Array2::from_shape_vec((2, 2), vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let mut psi: Array2<Real> = Array2::from_elem((4, 2), 7.0);
        let mut phi: Array1<Real> = Array1::from_elem(2, 7.0);

        CpcmModel::get_psi(&charges, &mut psi).unwrap();
        CpcmModel::get_phi(&charges, &jmat, &mut phi).unwrap();

        assert!((psi[[0, 0]] + 0.5 * SQRT_4PI).abs() < 1.0e-12);
        assert!((psi[[0, 1]] - 0.25 * SQRT_4PI).abs() < 1.0e-12);
        for ilm in 1..psi.nrows() {
            for atom in 0..psi.ncols() {
                assert!(psi[[ilm, atom]].abs() < 1.0e-12);
            }
        }
        assert!((phi[0] - 0.0).abs() < 1.0e-12);
        assert!((phi[1] - (-0.5 * 3.0 + 0.25 * 4.0)).abs() < 1.0e-12);
    }

    #[test]
    fn test_efld_mirrors_upstream_helper_name() {
        let src: Array1<Real> = Array1::from_vec(vec![2.0]);
        let csrc: Array2<Real> = Array2::from_shape_vec((3, 1), vec![0.0, 0.0, 0.0]).unwrap();
        let ctrg: Array2<Real> =
            Array2::from_shape_vec((3, 2), vec![1.0, 0.0, 0.0, 2.0, 0.0, 0.0]).unwrap();
        let mut ef: Array2<Real> = Array2::from_elem((3, 2), 9.0);

        CpcmModel::efld(1, &src, &csrc, 2, &ctrg, &mut ef).unwrap();

        assert!((ef[[0, 0]] - 2.0).abs() < 1.0e-12);
        assert!(ef[[1, 0]].abs() < 1.0e-12);
        assert!(ef[[2, 0]].abs() < 1.0e-12);
        assert!(ef[[0, 1]].abs() < 1.0e-12);
        assert!((ef[[1, 1]] - 0.5).abs() < 1.0e-12);
        assert!(ef[[2, 1]].abs() < 1.0e-12);
    }

    #[test]
    fn test_unsupported_grid_order_errors() {
        let mut model = CpcmModel::new(Solvent::water());
        model.parameters.grid_order = 79;
        let err = model.lebedev_order().unwrap_err();
        assert!(
            err.to_string()
                .contains("Unsupported CPCM Lebedev order: 79"),
            "unexpected error: {err:?}"
        );
    }

    #[test]
    fn test_switching_function_behavior() {
        let r_inner = 1.0;
        let r_outer = 2.0;
        assert!(CpcmModel::switching_function(0.5, r_inner, r_outer).abs() < 1.0e-10);
        assert!(CpcmModel::switching_function(1.0, r_inner, r_outer).abs() < 1.0e-10);
        assert!((CpcmModel::switching_function(2.0, r_inner, r_outer) - 1.0).abs() < 1.0e-10);
        assert!((CpcmModel::switching_function(3.0, r_inner, r_outer) - 1.0).abs() < 1.0e-10);
    }

    #[test]
    fn test_cavity_function_properties() {
        let value = CpcmModel::cavity_function(2.1, 2.0, 1.4, 0.2);
        assert!((0.0..=1.0).contains(&value));
    }

    #[test]
    fn test_gaussian_surface() {
        let center = 1.0;
        let sigma = 0.5;
        let g1 = CpcmModel::gaussian_surface(1.0, center, sigma);
        let g2 = CpcmModel::gaussian_surface(2.0, center, sigma);
        let g3 = CpcmModel::gaussian_surface(0.0, center, sigma);
        assert!(g1 > g2);
        assert!((g2 - g3).abs() < 1.0e-10);
    }

    #[test]
    fn test_cpcm_calculation_populates_dd_cache_and_surface_areas() {
        let structure = water_structure();
        let charges = Array1::from_vec(vec![-0.8, 0.4, 0.4]);
        let model = CpcmModel::new(Solvent::water());
        let state = model.calculate(&structure, &charges).unwrap();

        assert_eq!(state.born_radii.len(), structure.natoms);
        assert_eq!(state.surface_areas.len(), structure.natoms);
        assert!(state.born_radii.iter().all(|radius| *radius > 0.0));
        assert!(state.surface_areas.iter().all(|area| *area > 0.0));
        assert!(state.energy_elec.is_finite());
        assert!(state.energy_elec.abs() > 1.0e-8);

        let cache = state.cpcm_cache.as_ref().expect("CPCM cache should exist");
        for (state_area, cache_area) in state.surface_areas.iter().zip(cache.surface_areas.iter()) {
            assert!((state_area - cache_area).abs() < 1.0e-12);
        }
    }

    #[test]
    fn test_cpcm_state_energy_matches_ddcosmo_runtime_energy() {
        let structure = water_structure();
        let charges = Array1::from_vec(vec![-0.8, 0.4, 0.4]);
        let model = CpcmModel::new(Solvent::water());
        let state = model.calculate(&structure, &charges).unwrap();
        let cache = state.cpcm_cache.as_ref().unwrap();
        let dd_energy = model.dd_energy(cache);

        assert!((state.energy_elec - dd_energy).abs() < 1.0e-12);
        assert!((state.energy - dd_energy).abs() < 1.0e-12);
    }

    #[test]
    fn test_cpcm_runtime_cache_dimensions_are_consistent() {
        let structure = water_structure();
        let charges = Array1::from_vec(vec![-0.8, 0.4, 0.4]);
        let model = CpcmModel::new(Solvent::water());
        let cache = model.dd_runtime_cache(&structure, &charges).unwrap();
        let zeta = cache.dd.get_zeta(model.dd_keps(), &cache.adjoint).unwrap();
        let grad = cache
            .dd
            .get_deriv(model.dd_keps(), &cache.phi, &cache.sigma, &cache.adjoint)
            .unwrap();

        assert_eq!(cache.psi.shape(), &[cache.dd.nylm, cache.dd.nat]);
        assert_eq!(cache.sigma.shape(), &[cache.dd.nylm, cache.dd.nat]);
        assert_eq!(cache.adjoint.shape(), &[cache.dd.nylm, cache.dd.nat]);
        assert_eq!(cache.jmat.shape(), &[cache.dd.ncav, cache.dd.nat]);
        assert_eq!(zeta.len(), cache.dd.ncav);
        assert_eq!(grad.shape(), &[3, cache.dd.nat]);
        assert!(zeta.iter().all(|value: &Real| value.is_finite()));
        assert!(grad.iter().all(|value: &Real| value.is_finite()));
    }

    #[test]
    fn test_cpcm_runtime_direct_and_adjoint_fixed_points_are_small() {
        let structure = water_structure();
        let charges = Array1::from_vec(vec![-0.8, 0.4, 0.4]);
        let model = CpcmModel::new(Solvent::water());
        let cache = model.dd_runtime_cache(&structure, &charges).unwrap();

        let direct_rhs = cache.dd.direct_rhs_from_phi(&cache.phi).unwrap();
        let direct_offdiag = cache.dd.lx(&cache.sigma).unwrap();
        let direct_next = cache.dd.ldm1x(&(&direct_rhs - &direct_offdiag)).unwrap();
        let direct_residual = (&direct_next - &cache.sigma)
            .iter()
            .fold(0.0_f64, |acc: f64, value: &Real| acc.max(value.abs()));

        let adjoint_offdiag = cache.dd.lstarx(&cache.adjoint).unwrap();
        let adjoint_next = cache.dd.ldm1x(&(&cache.psi - &adjoint_offdiag)).unwrap();
        let adjoint_residual = (&adjoint_next - &cache.adjoint)
            .iter()
            .fold(0.0_f64, |acc: f64, value: &Real| acc.max(value.abs()));

        assert!(direct_residual < 1.0e-8);
        assert!(adjoint_residual < 1.0e-8);
    }

    #[test]
    fn test_cpcm_atom_potential_matches_energy_finite_difference() {
        let structure = diatomic_structure();
        let charges = Array1::from_vec(vec![-0.5, 0.5]);
        let model = CpcmModel::new(Solvent::water());
        let state = model.calculate(&structure, &charges).unwrap();
        let potential = model
            .atom_potential(&structure, &charges, Some(&state))
            .unwrap()
            .unwrap();

        let delta = 1.0e-6;
        for atom in 0..charges.len() {
            let mut plus = charges.clone();
            let mut minus = charges.clone();
            plus[atom] += delta;
            minus[atom] -= delta;
            let e_plus = model.calculate(&structure, &plus).unwrap().energy;
            let e_minus = model.calculate(&structure, &minus).unwrap().energy;
            let numerical = (e_plus - e_minus) / (2.0 * delta);
            assert!((potential[atom] - numerical).abs() < 1.0e-5);
        }
    }

    #[test]
    fn test_cpcm_gradient_water_molecule() {
        let structure = water_structure();
        let charges = Array1::from_vec(vec![-0.8, 0.4, 0.4]);
        let grad = CpcmModel::new(Solvent::water())
            .gradient(&structure, &charges, None)
            .unwrap();

        assert_eq!(grad.nrows(), structure.natoms);
        assert_eq!(grad.ncols(), 3);
        assert!(grad.iter().all(|value: &Real| value.is_finite()));
    }

    #[test]
    fn test_cpcm_gradient_from_cached_state_matches_direct_gradient() {
        let structure = diatomic_structure();
        let charges = Array1::from_vec(vec![-0.5, 0.5]);
        let model = CpcmModel::new(Solvent::water());
        let state = model.calculate(&structure, &charges).unwrap();
        assert!(state.cpcm_cache.is_some());

        let cached_gradient = model
            .gradient_from_state(&structure, &charges, &state, None)
            .unwrap();
        let direct_gradient = model.gradient(&structure, &charges, None).unwrap();

        for (cached, direct) in cached_gradient.iter().zip(direct_gradient.iter()) {
            assert!((cached - direct).abs() < 1.0e-10);
        }
    }

    #[test]
    fn test_cpcm_gradient_from_state_rejects_missing_adjoint_cache() {
        let structure = diatomic_structure();
        let charges = Array1::from_vec(vec![-0.5, 0.5]);
        let model = CpcmModel::new(Solvent::water());
        let mut state = model.calculate(&structure, &charges).unwrap();
        state.cpcm_cache.as_mut().unwrap().adjoint = Array2::zeros((0, 0));

        let err = model
            .gradient_from_state(&structure, &charges, &state, None)
            .unwrap_err();

        assert!(format!("{err}").contains("CPCM cache adjoint dimension mismatch"));
    }

    #[test]
    fn test_cpcm_gradient_finite_difference() {
        let positions = vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.0, 0.0, 0.0)];
        let elements = vec![Element::Oxygen, Element::Hydrogen];
        let structure = Structure {
            natoms: 2,
            elements: elements.clone(),
            positions: positions.clone(),
            lattice: None,
            periodic: PeriodicBoundary::None,
            charges: None,
            total_charge: 0.0,
            num_unpaired: 0,
        };

        let model = CpcmModel::new(Solvent::water());
        let charges = Array1::from_vec(vec![-0.5, 0.5]);
        let analytical_grad = model.gradient(&structure, &charges, None).unwrap();

        let delta = 1.0e-4;
        let mut numerical_grad = Array2::zeros((2, 3));
        for atom_idx in 0..2 {
            for coord in 0..3 {
                let mut pos_plus = positions.clone();
                match coord {
                    0 => pos_plus[atom_idx].x += delta,
                    1 => pos_plus[atom_idx].y += delta,
                    2 => pos_plus[atom_idx].z += delta,
                    _ => unreachable!(),
                }
                let struct_plus = Structure {
                    natoms: 2,
                    elements: elements.clone(),
                    positions: pos_plus,
                    lattice: None,
                    periodic: PeriodicBoundary::None,
                    charges: None,
                    total_charge: 0.0,
                    num_unpaired: 0,
                };
                let e_plus = model.calculate(&struct_plus, &charges).unwrap().energy;

                let mut pos_minus = positions.clone();
                match coord {
                    0 => pos_minus[atom_idx].x -= delta,
                    1 => pos_minus[atom_idx].y -= delta,
                    2 => pos_minus[atom_idx].z -= delta,
                    _ => unreachable!(),
                }
                let struct_minus = Structure {
                    natoms: 2,
                    elements: elements.clone(),
                    positions: pos_minus,
                    lattice: None,
                    periodic: PeriodicBoundary::None,
                    charges: None,
                    total_charge: 0.0,
                    num_unpaired: 0,
                };
                let e_minus = model.calculate(&struct_minus, &charges).unwrap().energy;
                numerical_grad[[atom_idx, coord]] = (e_plus - e_minus) / (2.0 * delta);
            }
        }

        for i in 0..2 {
            for d in 0..3 {
                let diff = (analytical_grad[[i, d]] - numerical_grad[[i, d]]).abs();
                let max_val = analytical_grad[[i, d]]
                    .abs()
                    .max(numerical_grad[[i, d]].abs());
                let rel_diff = if max_val > 1.0e-10 {
                    diff / max_val
                } else {
                    diff
                };
                assert!(rel_diff < 0.1 || diff < 5.0e-3);
            }
        }
    }

    #[test]
    fn test_gradient_translational_invariance() {
        let structure = diatomic_structure();
        let charges = Array1::from_vec(vec![-0.5, 0.5]);
        let gradient = CpcmModel::new(Solvent::water())
            .gradient(&structure, &charges, None)
            .unwrap();

        let mut sum_grad = [0.0, 0.0, 0.0];
        for i in 0..gradient.nrows() {
            sum_grad[0] += gradient[[i, 0]];
            sum_grad[1] += gradient[[i, 1]];
            sum_grad[2] += gradient[[i, 2]];
        }

        let norm =
            (sum_grad[0] * sum_grad[0] + sum_grad[1] * sum_grad[1] + sum_grad[2] * sum_grad[2])
                .sqrt();
        assert!(norm < 1.0e-2);
    }

    #[test]
    fn test_cpcm_interaction_requires_update() {
        let structure = diatomic_structure();
        let wavefunction = wavefunction_with_charges(Array1::from_vec(vec![-0.5, 0.5]));
        let model = CpcmModel::new(Solvent::water());
        let err = model
            .get_energy(
                &Context::default(),
                &structure,
                &mut ContainerCache::new(),
                &wavefunction,
            )
            .unwrap_err();
        assert!(format!("{err}").contains("call update() first"));
    }

    #[test]
    fn test_cpcm_interaction_energy_matches_state_energy() {
        let structure = diatomic_structure();
        let charges = Array1::from_vec(vec![-0.5, 0.5]);
        let wavefunction = wavefunction_with_charges(charges.clone());
        let model = CpcmModel::new(Solvent::water());
        let state = model.calculate(&structure, &charges).unwrap();
        let mut cache = ContainerCache::new();
        model.update(&structure, &mut cache).unwrap();
        let basis = crate::basis::BasisSet::new_gfn2(&structure).unwrap();
        let mut potential = ScfPotentialScratch::new(&structure, &basis, 1);
        model
            .get_potential(
                &Context::default(),
                &structure,
                &mut cache,
                &wavefunction,
                &mut potential,
            )
            .unwrap();

        let interaction_energy = model
            .get_energy(&Context::default(), &structure, &mut cache, &wavefunction)
            .unwrap();

        assert!((interaction_energy - state.energy).abs() < 1.0e-9);
    }

    #[test]
    fn test_cpcm_interaction_energy_requires_prepared_state() {
        let structure = diatomic_structure();
        let charges = Array1::from_vec(vec![-0.5, 0.5]);
        let wavefunction = wavefunction_with_charges(charges);
        let model = CpcmModel::new(Solvent::water());
        let mut cache = ContainerCache::new();
        model.update(&structure, &mut cache).unwrap();

        let err = model
            .get_energy(&Context::default(), &structure, &mut cache, &wavefunction)
            .unwrap_err();
        assert!(format!("{err}").contains("call get_potential() first"));
    }
}
