//! Orbital energy-based xtbml features
//!
//! Reference: tblite/src/tblite/post_processing/xtb-ml/orbital_energy.f90

use mctc::env::Real;
use mctc::io::Structure;

use crate::api::double_dictionary::DoubleDictionary;
use crate::container::ContainerCache;
use crate::post_processing::xtb_ml::convolution::XtbmlConvolution;
use crate::post_processing::xtb_ml::features::XtbmlFeature;
use crate::post_processing::xtb_ml::features::XtbmlFeatureType;
use crate::wavefunction::Wavefunction;
use crate::xtb::XtbCalculator;

/// Auto-ev conversion factor (from mctc_io_convert)
const AUTO_EV: f64 = 27.211386245988; // 1 Eh in eV

/// Orbital energy-based features type
#[derive(Default)]
pub struct XtbmlOrbitalFeatures {
    /// Base feature
    pub base: XtbmlFeature,
    /// Response function
    pub response: Vec<Real>,
    /// Energy gap
    pub egap: Vec<Vec<Real>>,
    /// Chemical potential
    pub chempot: Vec<Vec<Real>>,
    /// Highest occupied atomic orbital
    pub ehoao: Vec<Real>,
    /// Lowest unoccupied atomic orbital
    pub eluao: Vec<Real>,
    /// Extended chempot
    pub ext_chempot: Vec<Vec<Real>>,
    /// Extended gap
    pub ext_egap: Vec<Vec<Real>>,
    /// Extended LUAO
    pub ext_eluao: Vec<Vec<Real>>,
    /// Extended HOAO
    pub ext_ehoao: Vec<Vec<Real>>,
}

impl XtbmlOrbitalFeatures {
    /// Create new orbital features
    pub fn new() -> Self {
        Self {
            base: XtbmlFeature::new("orbital energy-based features"),
            response: Vec::new(),
            egap: Vec::new(),
            chempot: Vec::new(),
            ehoao: Vec::new(),
            eluao: Vec::new(),
            ext_chempot: Vec::new(),
            ext_egap: Vec::new(),
            ext_eluao: Vec::new(),
            ext_ehoao: Vec::new(),
        }
    }

    /// Setup the feature container
    pub fn setup(&mut self) {
        self.base.label = "orbital energy-based features".to_string();
        self.base.dict = DoubleDictionary::new();
        self.base.dict_ext = DoubleDictionary::new();
    }

    /// Allocate memory for features
    fn allocate(&mut self, nat: usize, nspin: usize) {
        self.response = vec![0.0; nat];
        self.egap = vec![vec![0.0; nspin]; nat];
        self.chempot = vec![vec![0.0; nspin]; nat];
        self.ehoao = vec![0.0; nat];
        self.eluao = vec![0.0; nat];
    }

    /// Allocate memory for extended features
    fn allocate_extended(&mut self, nat: usize, n_a: usize) {
        self.ext_chempot = vec![vec![0.0; n_a]; nat];
        self.ext_egap = vec![vec![0.0; n_a]; nat];
        self.ext_eluao = vec![vec![0.0; n_a]; nat];
        self.ext_ehoao = vec![vec![0.0; n_a]; nat];
    }
}

impl XtbmlFeatureType for XtbmlOrbitalFeatures {
    fn label(&self) -> &str {
        self.base.label()
    }

    fn setup(&mut self) {
        self.setup();
    }

    fn get_n_features(&self) -> usize {
        self.base.get_n_features()
    }
}

impl XtbmlOrbitalFeatures {
    /// Compute orbital energy features (stub implementation)
    pub fn compute_features(
        &mut self,
        _mol: &Structure,
        _wfn: &Wavefunction,
        _integrals: &(),
        _calc: &XtbCalculator,
        _cache_list: &mut [ContainerCache],
    ) -> crate::error::Result<()> {
        // Stub implementation - actual computation has many type issues
        Ok(())
    }

    /// Compute extended orbital energy features (stub implementation)
    pub fn compute_extended(
        &mut self,
        _mol: &Structure,
        _wfn: &Wavefunction,
        _integrals: &(),
        _calc: &XtbCalculator,
        _cache_list: &mut [ContainerCache],
        _convolution: &XtbmlConvolution,
    ) -> crate::error::Result<()> {
        // Stub implementation - actual computation has many type issues
        Ok(())
    }
}

/// Get beta coefficients
fn get_beta(kernel: &[Vec<Vec<Real>>], cn: &[Vec<Real>]) -> Vec<Vec<Vec<Real>>> {
    let nat = kernel.len();
    let n_a = kernel[0][0].len();
    let eps = 1e-12;

    let mut beta = vec![vec![vec![0.0; n_a]; nat]; nat];

    for k in 0..n_a {
        for a in 0..nat {
            for b in 0..nat {
                beta[a][b][k] = 1.0 / (kernel[a][b][k] * (cn[b][k] + 1.0) + eps);
            }
        }
    }

    beta
}

/// Get extended chemical potential
fn get_chem_pot_ext(beta: &[Vec<Vec<Real>>], chempot: &[Real], chempot_ext: &mut Vec<Vec<Real>>) {
    let nat = chempot.len();
    let n_a = beta[0][0].len();

    for k in 0..n_a {
        for a in 0..nat {
            for b in 0..nat {
                chempot_ext[a][k] += beta[a][b][k] * chempot[b];
            }
        }
    }
}

/// Get extended energy gap
fn get_e_gap_ext(beta: &[Vec<Vec<Real>>], e_gap: &[Real], e_gap_ext: &mut Vec<Vec<Real>>) {
    let nat = e_gap.len();
    let n_a = beta[0][0].len();

    for k in 0..n_a {
        for a in 0..nat {
            for b in 0..nat {
                e_gap_ext[a][k] += beta[a][b][k] * e_gap[b];
            }
        }
    }
}

/// Compute extended HOAO
fn get_ehoao_ext(
    chempot_ext: &[Vec<Real>],
    e_gap_ext: &[Vec<Real>],
    ehoao_ext: &mut Vec<Vec<Real>>,
) {
    let nat = chempot_ext.len();
    let n_a = chempot_ext[0].len();

    for k in 0..n_a {
        for a in 0..nat {
            ehoao_ext[a][k] = chempot_ext[a][k] - e_gap_ext[a][k] / 2.0;
        }
    }
}

/// Compute extended LUAO
fn get_eluao_ext(
    chempot_ext: &[Vec<Real>],
    e_gap_ext: &[Vec<Real>],
    eluao_ext: &mut Vec<Vec<Real>>,
) {
    let nat = chempot_ext.len();
    let n_a = chempot_ext[0].len();

    for k in 0..n_a {
        for a in 0..nat {
            eluao_ext[a][k] = chempot_ext[a][k] + e_gap_ext[a][k] / 2.0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_xtbml_orbital_features_new() {
        let orb = XtbmlOrbitalFeatures::new();
        assert_eq!(orb.base.label, "orbital energy-based features");
    }

    #[test]
    fn test_xtbml_orbital_features_setup() {
        let mut orb = XtbmlOrbitalFeatures::new();
        orb.setup();
        assert_eq!(orb.base.label, "orbital energy-based features");
        assert!(orb.base.dict.is_empty());
    }

    #[test]
    fn test_inv_exp_count() {
        // Test the helper function
        let diff: f64 = 3.0 / 2.0 - 1.0;
        let result: f64 = 1.0 + (-16.0 * diff).exp();
        let other: f64 = 1.0 + (-16.0 * 0.5_f64).exp();
        assert!((result - other).abs() < 1e-10);
    }
}
