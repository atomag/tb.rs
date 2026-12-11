// SPDX-License-Identifier: LGPL-3.0-or-later
//! High-level D4 dispersion energy helpers and cutoff configuration.
//!
//! All numerical evaluation delegates to the single fast [`crate::d4::D4Dispersion`]
//! engine (sparse ATM neighbor lists, factorized pair kernels, parallel chunking).

use mctc::io::{Lattice, PeriodicBoundary, Structure};
use nalgebra::Vector3;

use crate::d4::damping::RationalDampingParameters;
use crate::d4::engine::{D4Dispersion, DispersionCache};
use crate::d4::model::D4Model;

/// Dispersion energy components (in Hartree).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DispersionEnergy {
    /// Total dispersion energy (two-body + three-body).
    pub total: f64,
    /// Two-body dispersion energy (C6 + C8).
    pub two_body: f64,
    /// Three-body dispersion energy (ATM term).
    pub three_body: f64,
}

impl DispersionEnergy {
    /// Create a zero `DispersionEnergy`.
    pub fn zero() -> Self {
        Self {
            total: 0.0,
            two_body: 0.0,
            three_body: 0.0,
        }
    }

    /// Return the total dispersion energy.
    pub fn energy(&self) -> f64 {
        self.total
    }

    /// Return the two-body contribution.
    pub fn two_body_energy(&self) -> f64 {
        self.two_body
    }

    /// Return the three-body contribution.
    pub fn three_body_energy(&self) -> f64 {
        self.three_body
    }
}

/// Realspace cutoffs for D4 dispersion calculations (in Bohr).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RealspaceCutoff {
    /// Cutoff for coordination number calculation (Bohr).
    pub cn: f64,
    /// Cutoff for two-body dispersion (Bohr).
    pub disp2: f64,
    /// Cutoff for three-body dispersion (Bohr).
    pub disp3: f64,
}

impl Default for RealspaceCutoff {
    fn default() -> Self {
        Self {
            cn: 30.0,
            disp2: 60.0,
            disp3: 15.0,
        }
    }
}

impl RealspaceCutoff {
    /// Create new cutoffs with explicit values (Bohr).
    pub fn new(cn: f64, disp2: f64, disp3: f64) -> Self {
        Self { cn, disp2, disp3 }
    }
}

/// Convenience properties bundle returned by standalone D4 wrappers.
#[derive(Debug, Clone)]
pub struct Properties {
    /// Dispersion energy breakdown.
    pub energy: DispersionEnergy,
    /// Optional Cartesian gradient (Hartree/Bohr).
    pub gradient: Option<Vec<Vector3<f64>>>,
    /// Optional virial / strain derivative (Hartree).
    pub sigma: Option<[[f64; 3]; 3]>,
}

/// Enumerate lattice translation vectors within `cutoff` (Bohr).
pub fn get_lattice_points(
    periodic: &PeriodicBoundary,
    lattice: &Option<Lattice>,
    cutoff: f64,
) -> Vec<Vector3<f64>> {
    let mut translations = vec![Vector3::new(0.0, 0.0, 0.0)];
    let Some(lat) = lattice else {
        return translations;
    };
    let a_len = lat.vectors.column(0).norm();
    let b_len = lat.vectors.column(1).norm();
    let c_len = lat.vectors.column(2).norm();
    let na = ((cutoff / a_len).ceil() as isize).max(0);
    let nb = ((cutoff / b_len).ceil() as isize).max(0);
    let nc = ((cutoff / c_len).ceil() as isize).max(0);
    let (ra, rb, rc) = match periodic {
        PeriodicBoundary::None => return translations,
        PeriodicBoundary::Chain => (-na..=na, 0..=0, 0..=0),
        PeriodicBoundary::Slab => (-na..=na, -nb..=nb, 0..=0),
        PeriodicBoundary::Bulk => (-na..=na, -nb..=nb, -nc..=nc),
    };
    translations.clear();
    for ia in ra {
        for ib in rb.clone() {
            for ic in rc.clone() {
                translations.push(
                    lat.vectors.column(0) * (ia as f64)
                        + lat.vectors.column(1) * (ib as f64)
                        + lat.vectors.column(2) * (ic as f64),
                );
            }
        }
    }
    translations
}

/// Compute DFT-D4 dispersion energy using EEQ charges through the unified fast engine.
pub fn compute_dispersion_energy(
    structure: &Structure,
    model: &D4Model,
    params: &RationalDampingParameters,
    cutoff: &RealspaceCutoff,
) -> DispersionEnergy {
    let engine = match D4Dispersion::standard(structure, *params, model.qmod)
        .with_cutoff(*cutoff)
    {
        Ok(engine) => engine,
        Err(_) => return DispersionEnergy::zero(),
    };
    let mut cache = DispersionCache::new(0);
    match engine.evaluate_eeq(structure, &mut cache, false) {
        Ok(res) => DispersionEnergy {
            total: res.energy,
            two_body: res.pair_energy,
            three_body: res.atm_energy,
        },
        Err(_) => DispersionEnergy::zero(),
    }
}

/// Compute DFT-D4 dispersion energy with caller-supplied atomic charges through the unified fast engine.
pub fn compute_dispersion_energy_with_charges(
    structure: &Structure,
    model: &D4Model,
    params: &RationalDampingParameters,
    cutoff: &RealspaceCutoff,
    charges: &[f64],
) -> DispersionEnergy {
    let engine = match D4Dispersion::standard(structure, *params, model.qmod)
        .with_cutoff(*cutoff)
    {
        Ok(engine) => engine,
        Err(_) => return DispersionEnergy::zero(),
    };
    let mut cache = DispersionCache::new(0);
    if engine.update_for_request(structure, &mut cache, false).is_err() {
        return DispersionEnergy::zero();
    }
    let three_body = engine
        .non_scf_energy_atomwise_prepared(structure, &mut cache)
        .map(|(energy, _)| energy)
        .unwrap_or(0.0);
    let two_body = engine.scf_energy(structure, &mut cache, charges).unwrap_or(0.0);
    DispersionEnergy {
        total: two_body + three_body,
        two_body,
        three_body,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::d4::D4QMod;
    use mctc::io::Element;
    use nalgebra::Point3;

    #[test]
    fn test_h2o_dispersion_is_negative_and_sums_components() {
        let elements = vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen];
        let positions = vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.96, 0.0, 0.0),
            Point3::new(-0.24, 0.93, 0.0),
        ];

        let structure = Structure::new(elements, positions).unwrap();
        let model = D4Model::new(&structure, D4QMod::Eeq);
        let params = RationalDampingParameters::GFN2_XTB;
        let cutoff = RealspaceCutoff::default();

        let energy = compute_dispersion_energy(&structure, &model, &params, &cutoff);

        assert!(energy.total < 0.0);
        let expected_total = energy.two_body + energy.three_body;
        assert!((energy.total - expected_total).abs() < 1e-10);
    }
}
