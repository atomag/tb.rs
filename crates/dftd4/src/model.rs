//! D4 dispersion model implementation
//!
//! Reference: dftd4/src/dftd4/model/d4.f90
//!
//! This module defines the D4Model struct, which calculates atomic polarizabilities
//! and dispersion coefficients (C6, C8) based on coordination numbers and partial charges.

use mctc::env::Real;
use mctc::io::Structure;

/// D4 charge model options
pub enum D4QMod {
    /// Electronegativity equilibration charges (EEQ)
    Eeq,
    /// GFN2-xTB Mulliken partial charges
    Gfn2,
    /// Bond-Capacity Electronegativity equilibration charges (EEQBC)
    EeqBc,
}

/// D4 dispersion model
#[derive(Debug)]
pub struct D4Model {
    /// Number of atoms coupled by pairwise parameters
    ncoup: usize,
    /// Charge scaling height
    ga: Real,
    /// Charge scaling steepness
    gc: Real,
    /// Weighting factor for CN interpolation
    wf: Real,
    /// Covalent radii for coordination number
    rcov: Vec<Real>,
    /// Electronegativity
    en: Vec<Real>,
    /// Effective nuclear charges
    zeff: Vec<Real>,
    /// Chemical hardness
    eta: Vec<Real>,
    /// Expectation values for C8 extrapolation
    r4r2: Vec<Real>,
    /// Number of reference systems per element
    ref_count: Vec<usize>,
    /// Number of Gaussian weights for each reference
    ngw: Vec<Vec<usize>>,
    /// Reference coordination numbers
    ref_cn: Vec<Vec<Real>>,
    /// Reference partial charges
    ref_q: Vec<Vec<Real>>,
    /// Reference dynamic polarizabilities
    ref_aiw: Vec<Vec<Vec<Real>>>,
    /// Reference C6 coefficients
    ref_c6: Vec<Vec<Vec<Vec<Real>>>>,
}

impl D4Model {
    /// Default maximum charge scaling height
    pub const GA_DEFAULT: Real = 3.0;
    /// Default charge scaling steepness
    pub const GC_DEFAULT: Real = 2.0;
    /// Default weighting factor for coordination number interpolation
    pub const WF_DEFAULT: Real = 6.0;

    /// Create a new D4 model instance from a molecular structure
    pub fn new(structure: &Structure, qmod: Option<D4QMod>) -> Self {
        let qmod = qmod.unwrap_or(D4QMod::Eeq);
        let nid = structure.elements.iter().map(|e| e.atomic_number()).collect::<std::collections::HashSet<_>>().len(); // Number of unique elements

        // Initialize fields
        let mut model = Self {
            ncoup: 1,
            ga: Self::GA_DEFAULT,
            gc: Self::GC_DEFAULT,
            wf: Self::WF_DEFAULT,
            rcov: Vec::with_capacity(nid),
            en: Vec::with_capacity(nid),
            zeff: Vec::with_capacity(nid),
            eta: Vec::with_capacity(nid),
            r4r2: Vec::with_capacity(nid),
            ref_count: Vec::with_capacity(nid),
            ngw: Vec::with_capacity(nid),
            ref_cn: Vec::with_capacity(nid),
            ref_q: Vec::with_capacity(nid),
            ref_aiw: Vec::with_capacity(nid),
            ref_c6: Vec::with_capacity(nid),
        };

        // TODO: Load element parameters (rcov, en, zeff, eta, r4r2, ref_count, ref_cn, ref_q, ref_aiw)
        // from reference data (currently not implemented, need to parse reference.inc)

        model
    }

    /// Calculate atomic polarizabilities from coordination numbers and partial charges
    pub fn get_polarizabilities(
        &self,
        structure: &Structure,
        coordination_numbers: &[Real],
        charges: &[Real],
    ) -> Vec<Real> {
        let nat = structure.natoms;
        let mut alpha = vec![0.0; nat];

        // TODO: Implement polarizability calculation
        alpha
    }

    /// Calculate C6 dispersion coefficients from coordination numbers and partial charges
    pub fn get_c6_coefficients(
        &self,
        structure: &Structure,
        coordination_numbers: &[Real],
        charges: &[Real],
    ) -> Vec<Vec<Real>> {
        let nat = structure.natoms;
        let mut c6 = vec![vec![0.0; nat]; nat];

        // TODO: Implement C6 coefficient calculation
        c6
    }

    /// Calculate C8 dispersion coefficients from coordination numbers and partial charges
    pub fn get_c8_coefficients(
        &self,
        structure: &Structure,
        coordination_numbers: &[Real],
        charges: &[Real],
    ) -> Vec<Vec<Real>> {
        let nat = structure.natoms;
        let mut c8 = vec![vec![0.0; nat]; nat];

        // TODO: Implement C8 coefficient calculation
        c8
    }
}

/// Charge scaling function for D4 model
fn zeta(ga: Real, gc: Real, qref: Real, qmod: Real) -> Real {
    if qmod < 0.0 {
        (ga).exp()
    } else {
        (ga * (1.0 - (gc * (1.0 - qref / qmod)).exp())).exp()
    }
}

/// Weighting function for coordination number interpolation
fn weight_cn(wf: Real, cn: Real, ref_cn: Real) -> Real {
    (-wf * (cn - ref_cn).powi(2)).exp()
}

#[cfg(test)]
mod tests {
    use super::*;
    use mctc::io::{Structure, Element};
    use nalgebra::Point3;

    #[test]
    fn test_zeta_function() {
        // Test zeta function for positive charges
        let ga = 3.0;
        let gc = 2.0;
        let qref = 0.0;
        let qmod = 0.5;
        let result = zeta(ga, gc, qref, qmod);
        assert!(result.is_finite());

        // Test zeta function for negative charges
        let qmod = -0.5;
        let result = zeta(ga, gc, qref, qmod);
        assert!(result.is_finite());
    }

    #[test]
    fn test_weight_cn() {
        // Test weight function for matching CN
        let wf = 6.0;
        let cn = 2.0;
        let ref_cn = 2.0;
        let result = weight_cn(wf, cn, ref_cn);
        assert!((result - 1.0).abs() < 1e-10);

        // Test weight function for different CN
        let ref_cn = 3.0;
        let result = weight_cn(wf, cn, ref_cn);
        assert!(result < 1.0);
        assert!(result > 0.0);
    }

    #[test]
    fn test_new_model() {
        // Test creating a new D4 model
        let elements = vec![Element::Hydrogen, Element::Hydrogen];
        let positions = vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.74, 0.0, 0.0),
        ];
        let structure = Structure::new(elements, positions).unwrap();
        let model = D4Model::new(&structure, Some(D4QMod::Eeq));

        assert_eq!(model.ncoup, 1);
        assert!((model.ga - D4Model::GA_DEFAULT).abs() < 1e-10);
        assert!((model.gc - D4Model::GC_DEFAULT).abs() < 1e-10);
        assert!((model.wf - D4Model::WF_DEFAULT).abs() < 1e-10);
    }
}
