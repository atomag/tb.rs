//! Cavity-Dispersion-Solvent (CDS) non-electrostatic solvation model.
//!
//! `E_CDS = sum_i A_i(R) * (gamma_i + h_eff_i * q_i^2)`
//!
//! - Cavitation/dispersion `sum_i gamma_i * A_i(R)` is purely geometric (usable in
//!   DFT, g-xTB, and fixed-charge calculators with analytic gradient, Hessian, and HVP).
//! - Hydrogen-bonding `sum_i h_eff_i * A_i(R) * q_i^2` is diagonal quadratic in atomic
//!   charges `q_i`, contributing `G^HB_ii = 2 * h_eff_i * A_i(R)` to atomic-charge
//!   quadratic kernels (e.g., CPU and resident GPU g-xTB SCF).

use crate::parameters::{lookup_cds_parameters, ParameterFlavor, ParameterSet};
use crate::radii::{d3_radius_bohr, TBLITE_ANGSTROM_TO_BOHR};
use crate::sasa::{full_sphere_area, PreparedSasa, SasaSettings, SasaSwitch};
use crate::{CavityRadii, DerivativeOrder, SolvationError, SolvationEvaluation, SolvationResult};
use nalgebra::DMatrix;
use serde::{Deserialize, Serialize};

/// Configuration for CDS non-electrostatic solvation.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CdsSettings {
    /// Van der Waals radii (before adding `probe_bohr`). Default: `CavityRadii::D3 { scale: 1.0, probe_bohr: 0.0 }`.
    pub radii: CavityRadii,
    /// Solvent probe radius in bohr added to atomic radii for SASA.
    pub probe_bohr: f64,
    /// Smooth SASA discretization settings.
    #[serde(default)]
    pub sasa: SasaSettings,
    /// Element-indexed surface tensions (`hartree / bohr²`, index `Z - 1`) or per-atom tensions.
    pub tension: CdsCoefficientTable,
    /// Optional element-indexed or per-atom raw H-bond coefficients (`hartree / e²`, signed negative).
    /// When present, each atom's coefficient is divided by `4π (R_vdw + probe)²` unless `pre_scaled` is true.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hbond: Option<CdsCoefficientTable>,
    /// If true, `hbond` values are already divided by the full-sphere reference area `4π (R_vdw + probe)²`.
    #[serde(default)]
    pub hbond_pre_scaled: bool,
}

/// Per-element (`Z = 1..=len`) or per-atom coefficient specification.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum CdsCoefficientTable {
    /// Indexed by `atomic_number - 1`; elements beyond the table receive `0.0`.
    PerElement(Vec<f64>),
    /// Explicit coefficient per atom in structure order.
    PerAtom(Vec<f64>),
}

impl CdsCoefficientTable {
    pub fn validate(&self) -> SolvationResult<()> {
        let vals = match self {
            Self::PerElement(v) | Self::PerAtom(v) => v,
        };
        if vals.is_empty() || vals.iter().any(|x| !x.is_finite()) {
            return Err(SolvationError::InvalidInput(
                "CDS coefficient table must be nonempty and finite".into(),
            ));
        }
        Ok(())
    }

    pub fn resolve(&self, atomic_numbers: &[u8]) -> SolvationResult<Vec<f64>> {
        self.validate()?;
        match self {
            Self::PerElement(table) => Ok(atomic_numbers
                .iter()
                .map(|&z| {
                    let idx = usize::from(z);
                    if idx == 0 || idx > table.len() {
                        0.0
                    } else {
                        table[idx - 1]
                    }
                })
                .collect()),
            Self::PerAtom(vals) => {
                if vals.len() != atomic_numbers.len() {
                    return Err(SolvationError::InvalidInput(format!(
                        "per-atom CDS coefficient count ({}) does not match atom count ({})",
                        vals.len(),
                        atomic_numbers.len()
                    )));
                }
                Ok(vals.clone())
            }
        }
    }

    pub fn has_nonzero(&self) -> bool {
        let vals = match self {
            Self::PerElement(v) | Self::PerAtom(v) => v,
        };
        vals.iter().any(|&x| x != 0.0)
    }
}

impl CdsSettings {
    /// Resolve named CDS parameters on the common g-xTB cavity grid.
    pub fn gxtb_from_solvent(
        solvent: &str,
        flavor: ParameterFlavor,
        set: ParameterSet,
    ) -> SolvationResult<Self> {
        let mut settings = Self::from_solvent(solvent, flavor, set)?;
        settings.sasa.angular_points = 302;
        Ok(settings)
    }

    /// Load bundled static CDS parameters (including H-bond term) for a named solvent.
    pub fn from_solvent(
        solvent: &str,
        flavor: ParameterFlavor,
        set: ParameterSet,
    ) -> SolvationResult<Self> {
        let rec = lookup_cds_parameters(solvent, flavor, set)?;
        let has_hb = rec.hbond.iter().any(|&v| v != 0.0);
        Ok(Self {
            radii: CavityRadii::D3 {
                scale: 1.0,
                probe_bohr: 0.0,
            },
            probe_bohr: rec.probe_radius_angstrom * TBLITE_ANGSTROM_TO_BOHR,
            sasa: SasaSettings::default(),
            tension: CdsCoefficientTable::PerElement(rec.tension.to_vec()),
            hbond: has_hb.then(|| CdsCoefficientTable::PerElement(rec.hbond.to_vec())),
            hbond_pre_scaled: false,
        })
    }

    /// Load bundled static CDS cavitation/dispersion parameters WITHOUT the charge-dependent
    /// H-bond term (suitable for variational DFT where no atomic charge definition is coupled).
    pub fn from_solvent_cavitation_only(
        solvent: &str,
        flavor: ParameterFlavor,
        set: ParameterSet,
    ) -> SolvationResult<Self> {
        let mut settings = Self::from_solvent(solvent, flavor, set)?;
        settings.hbond = None;
        Ok(settings)
    }

    pub fn with_hbond(mut self, include_hbond: bool) -> Self {
        if !include_hbond {
            self.hbond = None;
        }
        self
    }

    pub fn with_sasa_settings(mut self, sasa: SasaSettings) -> Self {
        self.sasa = sasa;
        self
    }

    pub fn with_switch(mut self, switch: SasaSwitch) -> Self {
        self.sasa.switch = switch;
        self
    }

    /// Whether a nonzero charge-dependent H-bond term is active.
    pub fn has_hbond(&self) -> bool {
        self.hbond
            .as_ref()
            .is_some_and(CdsCoefficientTable::has_nonzero)
    }

    /// Return a copy with the charge-dependent H-bond term disabled (cavitation/dispersion only).
    pub fn cavitation_only(mut self) -> Self {
        self.hbond = None;
        self
    }

    pub fn validate(&self) -> SolvationResult<()> {
        self.radii.validate()?;
        if !self.probe_bohr.is_finite() || self.probe_bohr < 0.0 {
            return Err(SolvationError::InvalidInput(
                "CDS probe radius must be finite and non-negative".into(),
            ));
        }
        self.sasa.validate()?;
        self.tension.validate()?;
        if let Some(hb) = &self.hbond {
            hb.validate()?;
        }
        Ok(())
    }
}

/// Geometry-prepared CDS model sharing one [`PreparedSasa`] across energy,
/// charge-potential, gradient, mixed response, and Hessian queries.
#[derive(Clone, Debug)]
pub struct PreparedCds {
    sasa: PreparedSasa,
    tensions: Vec<f64>,
    /// Effective per-atom H-bond coefficient `h_eff_i` (`E_hb = sum_i h_eff_i * A_i * q_i^2`).
    hbond_eff: Vec<f64>,
    has_hbond: bool,
}

impl PreparedCds {
    pub fn new(
        positions_bohr: &[[f64; 3]],
        atomic_numbers: &[u8],
        settings: &CdsSettings,
    ) -> SolvationResult<Self> {
        settings.validate()?;
        let nat = positions_bohr.len();
        if nat == 0 || atomic_numbers.len() != nat {
            return Err(SolvationError::InvalidInput(
                "CDS requires nonempty matching position and atomic-number slices".into(),
            ));
        }
        let base_radii = settings.radii.resolve(atomic_numbers)?;
        let radii_with_probe: Vec<f64> = base_radii
            .iter()
            .map(|&r| r + settings.probe_bohr)
            .collect();
        let sasa = PreparedSasa::new(positions_bohr, &radii_with_probe, settings.sasa)?;
        let tensions = settings.tension.resolve(atomic_numbers)?;
        let hbond_eff = match &settings.hbond {
            Some(table) => {
                let raw = table.resolve(atomic_numbers)?;
                if settings.hbond_pre_scaled {
                    raw
                } else {
                    raw.into_iter()
                        .enumerate()
                        .map(|(i, h)| {
                            if h == 0.0 {
                                0.0
                            } else {
                                // Match tblite's D3 reference sphere scaling when D3 radii are available.
                                let r_ref =
                                    d3_radius_bohr(atomic_numbers[i]).unwrap_or(base_radii[i]);
                                let full_a = full_sphere_area(r_ref + settings.probe_bohr);
                                if full_a > 1.0e-12 {
                                    h / full_a
                                } else {
                                    0.0
                                }
                            }
                        })
                        .collect()
                }
            }
            None => vec![0.0; nat],
        };
        let has_hbond = hbond_eff.iter().any(|&h| h != 0.0);
        Ok(Self {
            sasa,
            tensions,
            hbond_eff,
            has_hbond,
        })
    }

    pub fn sasa(&self) -> &PreparedSasa {
        &self.sasa
    }

    pub fn natoms(&self) -> usize {
        self.sasa.natoms()
    }

    pub fn has_hbond(&self) -> bool {
        self.has_hbond
    }

    /// Non-SCF cavitation/dispersion energy `sum_i gamma_i * A_i`.
    pub fn cavitation_energy(&self) -> f64 {
        self.sasa
            .areas()
            .iter()
            .zip(&self.tensions)
            .map(|(&a, &g)| a * g)
            .sum()
    }

    /// Atom-resolved cavitation/dispersion energies `gamma_i * A_i`.
    pub fn cavitation_atom_energies(&self) -> Vec<f64> {
        self.sasa
            .areas()
            .iter()
            .zip(&self.tensions)
            .map(|(&a, &g)| a * g)
            .collect()
    }

    /// Analytic gradient of the cavitation/dispersion energy (`[nat][3]`).
    pub fn cavitation_gradient(&self) -> SolvationResult<Vec<[f64; 3]>> {
        let mut grad = vec![[0.0; 3]; self.natoms()];
        self.sasa
            .accumulate_weighted_gradient(&self.tensions, &mut grad)?;
        Ok(grad)
    }

    /// Single-pass analytic directional Hessian action `H_cav * direction`.
    pub fn cavitation_directional_action(
        &self,
        direction: &[[f64; 3]],
    ) -> SolvationResult<Vec<[f64; 3]>> {
        let mut action = vec![[0.0; 3]; self.natoms()];
        self.sasa.accumulate_weighted_directional_hessian(
            &self.tensions,
            direction,
            &mut action,
        )?;
        Ok(action)
    }

    /// Analytic Cartesian Hessian `(3N, 3N)` of the cavitation/dispersion energy.
    pub fn cavitation_hessian(&self) -> SolvationResult<DMatrix<f64>> {
        Ok(self.sasa.weighted_curvature(&self.tensions)?.1)
    }

    /// Diagonal quadratic charge kernel `G^HB_ii = 2 * h_eff_i * A_i`.
    ///
    /// Adding this diagonal to an atomic-charge reaction matrix `G` yields
    /// `E_hb = 0.5 * sum_i G^HB_ii * q_i^2 = sum_i h_eff_i * A_i * q_i^2`
    /// and SCF potential `V^HB_i = G^HB_ii * q_i`.
    pub fn hbond_kernel_diag(&self) -> Vec<f64> {
        self.sasa
            .areas()
            .iter()
            .zip(&self.hbond_eff)
            .map(|(&a, &h)| 2.0 * h * a)
            .collect()
    }

    fn validate_charges(&self, charges: &[f64]) -> SolvationResult<()> {
        if charges.len() != self.natoms() || charges.iter().any(|q| !q.is_finite()) {
            return Err(SolvationError::InvalidInput(
                "CDS H-bond evaluation requires one finite charge per atom".into(),
            ));
        }
        Ok(())
    }

    /// H-bond energy `sum_i h_eff_i * A_i * q_i^2`.
    pub fn hbond_energy(&self, charges: &[f64]) -> SolvationResult<f64> {
        self.validate_charges(charges)?;
        if !self.has_hbond {
            return Ok(0.0);
        }
        Ok(self
            .sasa
            .areas()
            .iter()
            .zip(&self.hbond_eff)
            .zip(charges)
            .map(|((&a, &h), &q)| h * a * q * q)
            .sum())
    }

    /// Atom-resolved H-bond energies `h_eff_i * A_i * q_i^2`.
    pub fn hbond_atom_energies(&self, charges: &[f64]) -> SolvationResult<Vec<f64>> {
        self.validate_charges(charges)?;
        Ok(self
            .sasa
            .areas()
            .iter()
            .zip(&self.hbond_eff)
            .zip(charges)
            .map(|((&a, &h), &q)| h * a * q * q)
            .collect())
    }

    /// Charge potential `dE_hb / dq_i = 2 * h_eff_i * A_i * q_i`.
    pub fn hbond_potential(&self, charges: &[f64]) -> SolvationResult<Vec<f64>> {
        self.validate_charges(charges)?;
        Ok(self
            .sasa
            .areas()
            .iter()
            .zip(&self.hbond_eff)
            .zip(charges)
            .map(|((&a, &h), &q)| 2.0 * h * a * q)
            .collect())
    }

    /// Fixed-charge explicit gradient of the H-bond energy (`[nat][3]`).
    pub fn hbond_gradient(&self, charges: &[f64]) -> SolvationResult<Vec<[f64; 3]>> {
        self.validate_charges(charges)?;
        let mut grad = vec![[0.0; 3]; self.natoms()];
        if !self.has_hbond {
            return Ok(grad);
        }
        let weights: Vec<f64> = self
            .hbond_eff
            .iter()
            .zip(charges)
            .map(|(&h, &q)| h * q * q)
            .collect();
        self.sasa
            .accumulate_weighted_gradient(&weights, &mut grad)?;
        Ok(grad)
    }

    /// Fixed-charge mixed geometry-charge response `d(G^HB q)/dR` in `(3N, N)` order
    /// (atom-major Cartesian rows, atom columns).
    pub fn hbond_mixed_geometry_charge_response(
        &self,
        charges: &[f64],
    ) -> SolvationResult<DMatrix<f64>> {
        self.validate_charges(charges)?;
        let n = self.natoms();
        let mut out = DMatrix::zeros(3 * n, n);
        if !self.has_hbond {
            return Ok(out);
        }
        let dsdr = self.sasa.area_derivatives();
        for atom in 0..n {
            let h = self.hbond_eff[atom];
            if h == 0.0 {
                continue;
            }
            let scale = 2.0 * h * charges[atom];
            for coord_atom in 0..n {
                for axis in 0..3 {
                    let da = dsdr[axis * n * n + coord_atom * n + atom];
                    out[(3 * coord_atom + axis, atom)] = scale * da;
                }
            }
        }
        Ok(out)
    }

    /// Combined cavitation + optional H-bond evaluation at fixed `charges`.
    pub fn evaluate_fixed_charges(
        &self,
        charges: Option<&[f64]>,
        order: DerivativeOrder,
    ) -> SolvationResult<SolvationEvaluation> {
        let mut weights = self.tensions.clone();
        if let Some(q) = charges {
            self.validate_charges(q)?;
            if self.has_hbond {
                for (w, (&h, &qi)) in weights.iter_mut().zip(self.hbond_eff.iter().zip(q)) {
                    *w += h * qi * qi;
                }
            }
        } else if self.has_hbond {
            return Err(SolvationError::InvalidInput(
                "CDS H-bond term requires atomic charges; use cavitation-only CDS for charge-independent evaluation".into(),
            ));
        }

        let energy: f64 = self
            .sasa
            .areas()
            .iter()
            .zip(&weights)
            .map(|(&a, &w)| a * w)
            .sum();
        let mut out = SolvationEvaluation {
            energy,
            gradient: None,
            hessian: None,
        };
        if order == DerivativeOrder::Energy {
            return Ok(out);
        }
        if order == DerivativeOrder::Hessian {
            let (grad, hess) = self.sasa.weighted_curvature(&weights)?;
            out.gradient = Some(grad);
            out.hessian = Some(hess);
        } else {
            let mut grad = vec![[0.; 3]; self.natoms()];
            self.sasa
                .accumulate_weighted_gradient(&weights, &mut grad)?;
            out.gradient = Some(grad);
        }
        Ok(out)
    }
}
