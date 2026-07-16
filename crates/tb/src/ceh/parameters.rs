//! CEH (Charge Extended Hückel) parameters
//!
//! Reference: tblite/src/tblite/ceh/parameters.f90
//!
//! This module provides parameter structures and accessors for the CEH method.

use crate::ceh::ceh_data;
use mctc::env::Real;
use mctc::io::Element;

/// Shell angular momentum types
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShellType {
    /// s orbital (l=0)
    S,
    /// p orbital (l=1)
    P,
    /// d orbital (l=2)
    D,
    /// f orbital (l=3)
    F,
}

impl ShellType {
    /// Create ShellType from integer value
    pub fn from_usize(n: usize) -> Option<Self> {
        match n {
            0 => Some(ShellType::S),
            1 => Some(ShellType::P),
            2 => Some(ShellType::D),
            3 => Some(ShellType::F),
            _ => None,
        }
    }

    /// Get angular momentum value
    pub fn angular_momentum(&self) -> usize {
        match self {
            ShellType::S => 0,
            ShellType::P => 1,
            ShellType::D => 2,
            ShellType::F => 3,
        }
    }

    /// Get number of functions for this shell type
    pub fn nfunctions(&self) -> usize {
        match self {
            ShellType::S => 1,
            ShellType::P => 3,
            ShellType::D => 5,
            ShellType::F => 7,
        }
    }
}

/// Parameters for a single shell in CEH
#[derive(Debug, Clone)]
pub struct ShellParams {
    /// Shell type (S, P, D, F)
    pub shell_type: ShellType,
    /// Principal quantum number
    pub principal_qn: usize,
    /// Slater orbital exponent (zeta)
    pub slater_zeta: Real,
    /// Number of primitive Gaussians (STO-NG)
    pub ngauss: usize,
    /// Self-energy (diagonal Hückel parameter at zero charge)
    pub self_energy: Real,
    /// Coordination number dependence
    pub kcn: Real,
    /// Electronegativity-weighted CN dependence
    pub kcn_en: Real,
    /// Reference occupation
    pub reference_occ: Real,
}

/// Borrowed view of parameters for a single element
#[derive(Debug, Clone)]
pub struct ElementParams<'a> {
    /// Atomic number (Z)
    pub atomic_number: usize,
    /// Number of shells
    pub nshell: usize,
    /// Shell parameters
    pub shells: &'a [ShellParams],
    /// H0 scaling factors (ksig, kpi, kdel)
    pub h0k: [Real; 3],
    /// Hubbard U parameter (chemical hardness)
    pub hubbard: Real,
    /// Hubbard U derivative (for third-order)
    pub hubbard_deriv: Real,
    /// Covalent radius (Bohr)
    pub cov_radius: Real,
    /// Pauling electronegativity
    pub pauling_en: Real,
    /// EN-weighted CN to charge scaling
    pub en_to_q: Real,
}

/// CEH method parameters container
#[derive(Debug, Clone)]
pub struct CehParameters {
    /// Element-specific shell parameters
    shell_params: Vec<Vec<ShellParams>>,
    /// Element-specific H0 scaling factors
    h0k: Vec<[Real; 3]>,
    /// Hubbard U values
    hubbard: Vec<Real>,
    /// Hubbard U derivatives
    hubbard_derivs: Vec<Real>,
    /// Covalent radii
    cov_radii: Vec<Real>,
    /// Pauling electronegativities
    pauling_en: Vec<Real>,
    /// EN to Q scaling factors
    en_to_q: Vec<Real>,
}

impl CehParameters {
    /// Create new CEH parameters for all supported elements
    pub fn new() -> Self {
        let mut shell_params = Vec::with_capacity(ceh_data::CEH_MAX_ELEM);
        let mut h0k = Vec::with_capacity(ceh_data::CEH_MAX_ELEM);
        let mut hubbard = Vec::with_capacity(ceh_data::CEH_MAX_ELEM);
        let mut hubbard_derivs = Vec::with_capacity(ceh_data::CEH_MAX_ELEM);
        let mut cov_radii = Vec::with_capacity(ceh_data::CEH_MAX_ELEM);
        let mut pauling_en = Vec::with_capacity(ceh_data::CEH_MAX_ELEM);
        let mut en_to_q = Vec::with_capacity(ceh_data::CEH_MAX_ELEM);

        for izp in 0..ceh_data::CEH_MAX_ELEM {
            let nshell = ceh_data::CEH_NSHELL[izp];
            let mut element_shells = Vec::with_capacity(nshell);

            for ish in 0..nshell {
                let shell_type = ShellType::from_usize(ceh_data::CEH_ANG_SHELL[izp][ish])
                    .expect("Invalid angular momentum in CEH data");

                element_shells.push(ShellParams {
                    shell_type,
                    principal_qn: ceh_data::CEH_PRINCIPAL_QN[izp][ish],
                    slater_zeta: ceh_data::CEH_SLATER_ZETA[izp][ish],
                    ngauss: ceh_data::CEH_NGAUSS[izp][ish],
                    self_energy: ceh_data::CEH_SELFENERGY[izp][ish],
                    kcn: ceh_data::CEH_KCN[izp][ish],
                    kcn_en: ceh_data::CEH_KCN_EN[izp][ish],
                    reference_occ: ceh_data::CEH_REFERENCE_OCC[izp][ish],
                });
            }

            shell_params.push(element_shells);
            h0k.push(ceh_data::CEH_H0K[izp]);
            hubbard.push(ceh_data::CEH_HUBBARD[izp]);
            hubbard_derivs.push(ceh_data::CEH_HUBBARD_DERIVS[izp]);
            cov_radii.push(ceh_data::CEH_COV_RADII[izp]);
            pauling_en.push(ceh_data::CEH_PAULING_EN[izp]);
            en_to_q.push(ceh_data::CEH_EN_TO_Q[izp]);
        }

        Self {
            shell_params,
            h0k,
            hubbard,
            hubbard_derivs,
            cov_radii,
            pauling_en,
            en_to_q,
        }
    }

    /// Get parameters for a specific element
    pub fn element_params(&self, element: Element) -> Option<ElementParams<'_>> {
        let z = element.atomic_number() as usize;
        if z == 0 || z > self.shell_params.len() {
            return None;
        }
        let izp = z - 1;

        Some(ElementParams {
            atomic_number: z,
            nshell: self.shell_params[izp].len(),
            shells: &self.shell_params[izp],
            h0k: self.h0k[izp],
            hubbard: self.hubbard[izp],
            hubbard_deriv: self.hubbard_derivs[izp],
            cov_radius: self.cov_radii[izp],
            pauling_en: self.pauling_en[izp],
            en_to_q: self.en_to_q[izp],
        })
    }

    /// Get parameters for an element by atomic number
    pub fn element_params_by_z(&self, z: usize) -> Option<ElementParams<'_>> {
        if z == 0 || z > self.shell_params.len() {
            return None;
        }
        let izp = z - 1;

        Some(ElementParams {
            atomic_number: z,
            nshell: self.shell_params[izp].len(),
            shells: &self.shell_params[izp],
            h0k: self.h0k[izp],
            hubbard: self.hubbard[izp],
            hubbard_deriv: self.hubbard_derivs[izp],
            cov_radius: self.cov_radii[izp],
            pauling_en: self.pauling_en[izp],
            en_to_q: self.en_to_q[izp],
        })
    }

    /// Get the number of shells for an element
    pub fn nshell(&self, element: Element) -> usize {
        let z = element.atomic_number() as usize;
        if z == 0 || z > self.shell_params.len() {
            return 0;
        }
        self.shell_params[z - 1].len()
    }

    /// Get the number of shells for an element by atomic number
    pub fn nshell_by_z(&self, z: usize) -> usize {
        if z == 0 || z > self.shell_params.len() {
            return 0;
        }
        self.shell_params[z - 1].len()
    }

    /// Get shell parameters for an element
    pub fn shell_params_for_element(&self, element: Element) -> Option<&[ShellParams]> {
        let z = element.atomic_number() as usize;
        if z == 0 || z > self.shell_params.len() {
            return None;
        }
        Some(&self.shell_params[z - 1])
    }

    /// Get shell parameters for an element by atomic number
    pub fn shell_params_by_z(&self, z: usize) -> Option<&[ShellParams]> {
        if z == 0 || z > self.shell_params.len() {
            return None;
        }
        Some(&self.shell_params[z - 1])
    }

    /// Get H0 scaling factors for an element
    pub fn h0k(&self, element: Element) -> Option<[Real; 3]> {
        let z = element.atomic_number() as usize;
        if z == 0 || z > self.h0k.len() {
            return None;
        }
        Some(self.h0k[z - 1])
    }

    /// Get Hubbard U for an element
    pub fn hubbard(&self, element: Element) -> Option<Real> {
        let z = element.atomic_number() as usize;
        if z == 0 || z > self.hubbard.len() {
            return None;
        }
        Some(self.hubbard[z - 1])
    }

    /// Get covalent radius for an element
    pub fn cov_radius(&self, element: Element) -> Option<Real> {
        let z = element.atomic_number() as usize;
        if z == 0 || z > self.cov_radii.len() {
            return None;
        }
        Some(self.cov_radii[z - 1])
    }

    /// Get the global scaling factor for total charge
    pub fn total_to_q(&self) -> Real {
        ceh_data::CEH_TOTAL_TO_Q
    }

    /// Get the maximum supported element
    pub fn max_elem(&self) -> usize {
        ceh_data::CEH_MAX_ELEM
    }

    /// Check if an element is supported
    pub fn is_supported(&self, element: Element) -> bool {
        let z = element.atomic_number() as usize;
        z > 0 && z <= ceh_data::CEH_MAX_ELEM
    }
}

impl Default for CehParameters {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_shell_type_conversions() {
        assert_eq!(ShellType::from_usize(0), Some(ShellType::S));
        assert_eq!(ShellType::from_usize(1), Some(ShellType::P));
        assert_eq!(ShellType::from_usize(2), Some(ShellType::D));
        assert_eq!(ShellType::from_usize(3), Some(ShellType::F));
        assert_eq!(ShellType::from_usize(4), None);
    }

    #[test]
    fn test_shell_type_properties() {
        assert_eq!(ShellType::S.angular_momentum(), 0);
        assert_eq!(ShellType::P.angular_momentum(), 1);
        assert_eq!(ShellType::D.angular_momentum(), 2);
        assert_eq!(ShellType::F.angular_momentum(), 3);

        assert_eq!(ShellType::S.nfunctions(), 1);
        assert_eq!(ShellType::P.nfunctions(), 3);
        assert_eq!(ShellType::D.nfunctions(), 5);
        assert_eq!(ShellType::F.nfunctions(), 7);
    }

    #[test]
    fn test_ceh_parameters_creation() {
        let params = CehParameters::new();
        assert_eq!(params.max_elem(), 103);
    }

    #[test]
    fn test_hydrogen_params() {
        let params = CehParameters::new();
        let h = Element::H;

        let elem_params = params.element_params(h).expect("H should be supported");
        assert_eq!(elem_params.atomic_number, 1);
        assert_eq!(elem_params.nshell, 1);
        assert_eq!(elem_params.shells.len(), 1);
        assert_eq!(elem_params.shells[0].shell_type, ShellType::S);
        assert_eq!(elem_params.shells[0].principal_qn, 1);
        assert!((elem_params.shells[0].slater_zeta - 1.3492227515).abs() < 1e-10);
        assert!((elem_params.shells[0].self_energy - (-0.5)).abs() < 1e-10);
    }

    #[test]
    fn test_carbon_params() {
        let params = CehParameters::new();
        let c = Element::C;

        let elem_params = params.element_params(c).expect("C should be supported");
        assert_eq!(elem_params.atomic_number, 6);
        assert_eq!(elem_params.nshell, 2); // s and p shells
        assert_eq!(elem_params.shells.len(), 2);
        assert_eq!(elem_params.shells[0].shell_type, ShellType::S);
        assert_eq!(elem_params.shells[1].shell_type, ShellType::P);
        assert_eq!(elem_params.shells[0].principal_qn, 2);
        assert_eq!(elem_params.shells[1].principal_qn, 2);
    }

    #[test]
    fn test_h0k_values() {
        let params = CehParameters::new();
        let h = Element::H;
        let h0k = params.h0k(h).expect("H should have h0k");
        assert!((h0k[0] - 2.3389142067).abs() < 1e-10);
        assert!((h0k[2] - 3.0).abs() < 1e-10); // kdel is 3.0 for all elements
    }

    #[test]
    fn test_hubbard_values() {
        let params = CehParameters::new();
        let h = Element::H;
        let hubbard = params.hubbard(h).expect("H should have hubbard");
        assert!((hubbard - 0.47259288).abs() < 1e-8);
    }

    #[test]
    fn test_unsupported_element() {
        let params = CehParameters::new();
        // Elements beyond Lr (Z=103) should not be supported
        assert!(!params.is_supported(Element::from_atomic_number(104).unwrap()));
    }
}
