//! GFN2-xTB parameters and calculator setup
//!
//! Reference: tblite/src/tblite/xtb/gfn2.f90
//!
//! This module implements the GFN2-xTB method as described in:
//! Grimme, S.; Bannwarth, C.; Shushkov, P. J. Chem. Theory Comput. 2017, 13, 1989-2009

use crate::env::Real;
use crate::xtb::param::XtbParameters;
use crate::xtb::spec::{BondType, HamiltonianSpec};
use mctc::io::Element;

/// GFN2-xTB method parameters
#[derive(Debug, Clone)]
pub struct Gfn2Parameters {
    // Dispersion parameters
    /// Scaling factor for dispersion energy
    pub s6: Real,
    /// Scaling factor for C8 dispersion
    pub s8: Real,
    /// Scaling factor for C9 dispersion
    pub s9: Real,
    /// Damping parameter a1
    pub a1: Real,
    /// Damping parameter a2
    pub a2: Real,

    // Repulsion parameters
    /// Repulsion exponent
    pub rep_kexp: Real,
    /// Repulsion length exponent
    pub rep_rexp: Real,
    /// Repulsion exponent for light elements
    pub rep_kexp_light: Real,

    // Hamiltonian parameters
    /// Energy scaling
    pub enscale: Real,
    /// Weight exponent
    pub wexp: Real,
    /// Diagonal scaling
    pub kdiag: [Real; 5],  // l from 0 to 4

    // Element-specific repulsion parameters
    /// Repulsion alpha per element
    pub rep_alpha: Vec<Real>,
    /// Effective nuclear charge per element
    pub rep_zeff: Vec<Real>,

    // Shell parameters
    pub selfenergy: Vec<Vec<Real>>,  // [element][shell]
    pub kcn: Vec<Vec<Real>>,
    pub kq1: Vec<Vec<Real>>,
    pub kq2: Vec<Vec<Real>>,
    pub hscale: Vec<Vec<Vec<Vec<Real>>>>,  // [element_i][element_j][shell_i][shell_j]
    pub shpoly: Vec<Vec<Real>>,
    pub refocc: Vec<Vec<Real>>,
    pub ksig: Vec<Vec<Real>>,  // [element_i][element_j]
    pub kpi: Vec<Vec<Real>>,
    pub kdel: Vec<Vec<Real>>,
}

impl Default for Gfn2Parameters {
    fn default() -> Self {
        // From tblite GFN2.f90:
        // s6 = 1.0_wp, s8 = 2.7_wp, a1 = 0.52_wp, a2 = 5.0_wp, s9 = 5.0_wp
        // rep_kexp = 1.5_wp, rep_kexp_light = 1.0_wp, rep_rexp = 1.0_wp
        // wexp = 0.5_wp, enscale = 2.0e-2_wp
        // kdiag(0:4) = [1.85_wp, 2.23_wp, spread(2.23_wp, 1, 3)]

        let max_elem = 86;
        let max_shell = 3;

        let selfenergy = vec![vec![0.0; max_shell]; max_elem + 1]; // 1-based
        let kcn = vec![vec![0.0; max_shell]; max_elem + 1];
        let kq1 = vec![vec![0.0; max_shell]; max_elem + 1];
        let kq2 = vec![vec![0.0; max_shell]; max_elem + 1];
        let hscale = vec![vec![vec![vec![0.0; max_shell]; max_shell]; max_elem + 1]; max_elem + 1]; // [i][j][ish][jsh]
        let shpoly = vec![vec![0.0; max_shell]; max_elem + 1];
        let refocc = vec![vec![0.0; max_shell]; max_elem + 1];
        let ksig = vec![vec![0.0; max_elem + 1]; max_elem + 1]; // [i][j]
        let kpi = vec![vec![0.0; max_elem + 1]; max_elem + 1];
        let kdel = vec![vec![0.0; max_elem + 1]; max_elem + 1];

        Self {
            // D4 dispersion parameters for GFN2
            s6: 1.0,
            s8: 2.7,
            s9: 5.0,
            a1: 0.52,
            a2: 5.0,

            // Repulsion parameters
            rep_kexp: 1.5,
            rep_rexp: 1.0,
            rep_kexp_light: 1.0,

            // Hamiltonian parameters
            enscale: 0.02,
            wexp: 0.5,
            kdiag: [1.85, 2.23, 2.23, 2.23, 2.23],

            // Element-specific (will be populated based on element parameters)
            rep_alpha: vec![0.0; max_elem + 1],
            rep_zeff: vec![0.0; max_elem + 1],

            selfenergy,
            kcn,
            kq1,
            kq2,
            hscale,
            shpoly,
            refocc,
            ksig,
            kpi,
            kdel,
        }
    }
}

impl Gfn2Parameters {
    /// Create parameters with D4 dispersion
    pub fn with_d4() -> Self {
        Self::default()
    }

    /// Create parameters with D3 dispersion (legacy)
    pub fn with_d3() -> Self {
        let mut params = Self::default();
        // D3 parameters differ
        params.s6 = 1.0000;
        params.s8 = 2.4000;
        params.a1 = 0.6300;
        params.a2 = 5.0000;
        params
    }
}

impl HamiltonianSpec for Gfn2Parameters {
    fn get_selfenergy(&self, element: Element, shell: usize) -> f64 {
        let atomic_number = element.atomic_number() as usize;
        if atomic_number < self.selfenergy.len() && shell < self.selfenergy[atomic_number].len() {
            self.selfenergy[atomic_number][shell] as f64
        } else {
            0.0
        }
    }

    fn get_cnshift(&self, cn: f64, element: Element, shell: usize) -> f64 {
        let atomic_number = element.atomic_number() as usize;
        if atomic_number < self.kcn.len() && shell < self.kcn[atomic_number].len() {
            self.kcn[atomic_number][shell] as f64 * cn
        } else {
            0.0
        }
    }

    fn get_cnenshift(&self, cn: f64, en: f64, element: Element, shell: usize) -> f64 {
        // TODO: implement EN-weighted CN shift
        0.0
    }

    fn get_q1shift(&self, q: f64, element: Element, shell: usize) -> f64 {
        let atomic_number = element.atomic_number() as usize;
        if atomic_number < self.kq1.len() && shell < self.kq1[atomic_number].len() {
            self.kq1[atomic_number][shell] as f64 * q
        } else {
            0.0
        }
    }

    fn get_q2shift(&self, q: f64, element: Element, shell: usize) -> f64 {
        let atomic_number = element.atomic_number() as usize;
        if atomic_number < self.kq2.len() && shell < self.kq2[atomic_number].len() {
            self.kq2[atomic_number][shell] as f64 * q * q
        } else {
            0.0
        }
    }

    fn get_hscale(
        &self,
        element_i: Element,
        element_j: Element,
        shell_i: usize,
        shell_j: usize,
    ) -> f64 {
        let ai = element_i.atomic_number() as usize;
        let aj = element_j.atomic_number() as usize;
        if ai < self.hscale.len()
            && aj < self.hscale[ai].len()
            && shell_i < self.hscale[ai][aj].len()
            && shell_j < self.hscale[ai][aj][shell_i].len()
        {
            self.hscale[ai][aj][shell_i][shell_j] as f64
        } else {
            0.0
        }
    }

    fn get_shpoly(&self, element: Element, shell: usize) -> f64 {
        let atomic_number = element.atomic_number() as usize;
        if atomic_number < self.shpoly.len() && shell < self.shpoly[atomic_number].len() {
            self.shpoly[atomic_number][shell] as f64
        } else {
            0.0
        }
    }

    fn get_reference_occ(&self, element: Element, shell: usize) -> f64 {
        let atomic_number = element.atomic_number() as usize;
        if atomic_number < self.refocc.len() && shell < self.refocc[atomic_number].len() {
            self.refocc[atomic_number][shell] as f64
        } else {
            0.0
        }
    }

    fn get_diat_scale(&self, element_i: Element, element_j: Element, bond_type: BondType) -> f64 {
        let ai = element_i.atomic_number() as usize;
        let aj = element_j.atomic_number() as usize;
        match bond_type {
            BondType::Sigma => {
                if ai < self.ksig.len() && aj < self.ksig[ai].len() {
                    self.ksig[ai][aj] as f64
                } else {
                    1.0
                }
            }
            BondType::Pi => {
                if ai < self.kpi.len() && aj < self.kpi[ai].len() {
                    self.kpi[ai][aj] as f64
                } else {
                    1.0
                }
            }
            BondType::Delta => {
                if ai < self.kdel.len() && aj < self.kdel[ai].len() {
                    self.kdel[ai][aj] as f64
                } else {
                    1.0
                }
            }
        }
    }
}

impl XtbParameters for Gfn2Parameters {
    fn method_name(&self) -> &'static str {
        "GFN2-xTB"
    }

    fn dispersion_type(&self) -> crate::xtb::param::DispersionType {
        crate::xtb::param::DispersionType::D4
    }

    fn s6(&self) -> Real {
        self.s6
    }

    fn s8(&self) -> Real {
        self.s8
    }

    fn a1(&self) -> Real {
        self.a1
    }

    fn a2(&self) -> Real {
        self.a2
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_gfn2_defaults() {
        let params = Gfn2Parameters::default();

        // Check D4 parameters
        assert!((params.s6 - 1.0).abs() < 1e-6);
        assert!((params.s8 - 0.9499).abs() < 1e-4);
        assert!((params.a1 - 0.9448).abs() < 1e-4);
        assert!((params.a2 - 8.9700).abs() < 1e-4);
    }

    #[test]
    fn test_method_name() {
        let params = Gfn2Parameters::default();
        assert_eq!(params.method_name(), "GFN2-xTB");
    }
}
