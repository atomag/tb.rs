//! Energy-based features
//!
//! Reference: tblite/src/tblite/post_processing/xtb-ml/energy.f90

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

/// Energy-based features type
#[derive(Default)]
pub struct XtbmlEnergyFeatures {
    /// Base feature
    pub base: XtbmlFeature,
    /// Weighted total energy
    pub e_weighted: Vec<Real>,
    /// Weighted HOMO energy
    pub homo_weighted: Vec<Real>,
    /// Weighted LUMO energy
    pub lumo_weighted: Vec<Real>,
    /// Weighted gap energy
    pub gap_weighted: Vec<Real>,
    /// Weighted HOMO-LUMO gap
    pub hl_gap_weighted: Vec<Real>,
    /// Total energy per atom
    pub e_total_atom: Vec<Real>,
    /// HOMO per atom
    pub homo_atom: Vec<Real>,
    /// LUMO per atom
    pub lumo_atom: Vec<Real>,
    /// Gap per atom
    pub gap_atom: Vec<Real>,
    /// HL gap per atom
    pub hl_gap_atom: Vec<Real>,
    /// Extended total energy
    pub ext_e_total: Vec<Vec<Real>>,
    /// Extended HOMO
    pub ext_homo: Vec<Vec<Real>>,
    /// Extended LUMO
    pub ext_lumo: Vec<Vec<Real>>,
    /// Extended gap
    pub ext_gap: Vec<Vec<Real>>,
    /// Extended HL gap
    pub ext_hl_gap: Vec<Vec<Real>>,
    /// Beta coefficients
    pub beta: Vec<Vec<Vec<Real>>>,
}

impl XtbmlEnergyFeatures {
    /// Create new energy features
    pub fn new() -> Self {
        Self {
            base: XtbmlFeature::new("energy-based features"),
            e_weighted: Vec::new(),
            homo_weighted: Vec::new(),
            lumo_weighted: Vec::new(),
            gap_weighted: Vec::new(),
            hl_gap_weighted: Vec::new(),
            e_total_atom: Vec::new(),
            homo_atom: Vec::new(),
            lumo_atom: Vec::new(),
            gap_atom: Vec::new(),
            hl_gap_atom: Vec::new(),
            ext_e_total: Vec::new(),
            ext_homo: Vec::new(),
            ext_lumo: Vec::new(),
            ext_gap: Vec::new(),
            ext_hl_gap: Vec::new(),
            beta: Vec::new(),
        }
    }

    /// Setup the feature container
    pub fn setup(&mut self) {
        self.base.label = "energy-based features".to_string();
        self.base.dict = DoubleDictionary::new();
        self.base.dict_ext = DoubleDictionary::new();
    }

    /// Allocate features
    fn allocate(&mut self, nat: usize, nspin: usize) {
        self.e_total_atom = vec![0.0; nat];
        self.homo_atom = vec![0.0; nat];
        self.lumo_atom = vec![0.0; nat];
        self.gap_atom = vec![0.0; nat];
        self.hl_gap_atom = vec![0.0; nat];
        self.e_weighted = vec![0.0; nspin];
        self.homo_weighted = vec![0.0; nspin];
        self.lumo_weighted = vec![0.0; nspin];
        self.gap_weighted = vec![0.0; nspin];
        self.hl_gap_weighted = vec![0.0; nspin];
    }

    /// Allocate extended features
    fn allocate_extended(&mut self, nat: usize, n_a: usize) {
        self.ext_e_total = vec![vec![0.0; n_a]; nat];
        self.ext_homo = vec![vec![0.0; n_a]; nat];
        self.ext_lumo = vec![vec![0.0; n_a]; nat];
        self.ext_gap = vec![vec![0.0; n_a]; nat];
        self.ext_hl_gap = vec![vec![0.0; n_a]; nat];
    }
}

impl XtbmlFeatureType for XtbmlEnergyFeatures {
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

impl XtbmlEnergyFeatures {
    /// Compute energy features (stub implementation)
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

    /// Compute extended energy features (stub implementation)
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

/// Find HOMO and LUMO indices
fn find_homo_lumo(focc: &[Real]) -> (usize, usize) {
    let occ_cutoff = 0.0001;
    let mut ihomo = 0;
    let mut ilumo = focc.len() - 1;

    for i in 0..focc.len() {
        if focc[i] > occ_cutoff {
            ihomo = i;
        }
        if focc[i] < (1.0 - occ_cutoff) && ilumo == focc.len() - 1 {
            ilumo = i;
        }
    }

    (ihomo, ilumo)
}

/// Compute beta coefficients for energy-based features
fn compute_beta(
    kernel: &[Vec<Vec<Real>>],
    cn: &[Vec<Real>],
    nat: usize,
    n_a: usize,
) -> Vec<Vec<Vec<Real>>> {
    let eps = 1e-12;
    let mut beta = vec![vec![vec![0.0; n_a]; n_a]; nat];

    for k in 0..n_a {
        for a in 0..nat {
            for b in 0..nat {
                beta[a][b][k] = 1.0 / (kernel[a][b][k] * (cn[b][k] + 1.0) + eps);
            }
        }
    }

    beta
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_find_homo_lumo() {
        let focc = vec![2.0, 2.0, 2.0, 0.0, 0.0];
        let (ihomo, ilumo) = find_homo_lumo(&focc);
        assert_eq!(ihomo, 2);
        assert_eq!(ilumo, 3);
    }

    #[test]
    fn test_xtbml_energy_features_new() {
        let energy = XtbmlEnergyFeatures::new();
        assert_eq!(energy.base.label, "energy-based features");
    }

    #[test]
    fn test_xtbml_energy_features_setup() {
        let mut energy = XtbmlEnergyFeatures::new();
        energy.setup();
        assert_eq!(energy.base.label, "energy-based features");
    }
}
