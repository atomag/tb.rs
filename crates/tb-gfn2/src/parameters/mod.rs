//! Canonical GFN2 parameters shared with the prepared-session adapter.

use tb_core::param::XtbParameters;
use tb_core::spec::{BondType, HamiltonianSpec};
use mctc::env::Real;
use mctc::io::Element;

pub mod basis;
mod builtin;
pub mod coulomb;
pub mod h0;
pub mod repulsion;
#[cfg(test)]
mod tests;

/// GFN2-xTB method parameters. The integration crate owns session configuration.
#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct Parameters {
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
    pub kdiag: [Real; 5], // l from 0 to 4

    // Element-specific repulsion parameters
    /// Repulsion alpha per element
    pub rep_alpha: Vec<Real>,
    /// Effective nuclear charge per element
    pub rep_zeff: Vec<Real>,

    // Shell parameters
    pub selfenergy: Vec<Vec<Real>>, // [element][shell]
    pub kcn: Vec<Vec<Real>>,
    pub kq1: Vec<Vec<Real>>,
    pub kq2: Vec<Vec<Real>>,
    pub hscale: Vec<Vec<Vec<Vec<Real>>>>, // [element_i][element_j][shell_i][shell_j]
    pub shpoly: Vec<Vec<Real>>,
    pub refocc: Vec<Vec<Real>>,
    pub ksig: Vec<Vec<Real>>, // [element_i][element_j]
    pub kpi: Vec<Vec<Real>>,
    pub kdel: Vec<Vec<Real>>,
    // Hubbard parameters
    /// Hubbard parameters [mshell, mshell, nid, nid]
    pub hubbard: Vec<Vec<Vec<Vec<Real>>>>,
    /// Hubbard exponent
    pub gexp: Real,
}

impl HamiltonianSpec for Parameters {
    fn get_selfenergy(&self, element: Element, shell: usize) -> f64 {
        let atomic_number = element.atomic_number() as usize;
        if atomic_number < self.selfenergy.len() && shell < self.selfenergy[atomic_number].len() {
            self.selfenergy[atomic_number][shell]
        } else {
            0.0
        }
    }

    fn get_cnshift(&self, cn: f64, element: Element, shell: usize) -> f64 {
        let atomic_number = element.atomic_number() as usize;
        if atomic_number < self.kcn.len() && shell < self.kcn[atomic_number].len() {
            self.kcn[atomic_number][shell] * cn
        } else {
            0.0
        }
    }

    fn get_cnenshift(&self, _cn: f64, _en: f64, _element: Element, _shell: usize) -> f64 {
        0.0
    }

    fn get_q1shift(&self, q: f64, element: Element, shell: usize) -> f64 {
        let atomic_number = element.atomic_number() as usize;
        if atomic_number < self.kq1.len() && shell < self.kq1[atomic_number].len() {
            self.kq1[atomic_number][shell] * q
        } else {
            0.0
        }
    }

    fn get_q2shift(&self, q: f64, element: Element, shell: usize) -> f64 {
        let atomic_number = element.atomic_number() as usize;
        if atomic_number < self.kq2.len() && shell < self.kq2[atomic_number].len() {
            self.kq2[atomic_number][shell] * q * q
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
            self.hscale[ai][aj][shell_i][shell_j]
        } else {
            0.0
        }
    }

    fn get_shpoly(&self, element: Element, shell: usize) -> f64 {
        let atomic_number = element.atomic_number() as usize;
        if atomic_number < self.shpoly.len() && shell < self.shpoly[atomic_number].len() {
            self.shpoly[atomic_number][shell]
        } else {
            0.0
        }
    }

    fn get_reference_occ(&self, element: Element, shell: usize) -> f64 {
        let atomic_number = element.atomic_number() as usize;
        if atomic_number < self.refocc.len() && shell < self.refocc[atomic_number].len() {
            self.refocc[atomic_number][shell]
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
                    self.ksig[ai][aj]
                } else {
                    1.0
                }
            }
            BondType::Pi => {
                if ai < self.kpi.len() && aj < self.kpi[ai].len() {
                    self.kpi[ai][aj]
                } else {
                    1.0
                }
            }
            BondType::Delta => {
                if ai < self.kdel.len() && aj < self.kdel[ai].len() {
                    self.kdel[ai][aj]
                } else {
                    1.0
                }
            }
        }
    }
}

impl XtbParameters for Parameters {
    fn method_name(&self) -> &'static str {
        "GFN2-xTB"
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
