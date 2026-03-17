//! SCF Potential Module
//!
//! Implementation of the density dependent potential and its contribution
//! to the effective Hamiltonian.
//!
//! Reference: tblite/src/tblite/scf/potential.f90

use mctc::env::Real;
use mctc::io::Structure;
use ndarray::{Array2, Array3, Array4};

use crate::basis::BasisSet;

/// Type of potential contribution
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PotentialType {
    Coulomb,
    Dispersion,
    Repulsion,
    XC,
    Hamiltonian,
}

impl Default for PotentialType {
    fn default() -> Self {
        PotentialType::Coulomb
    }
}

/// Container for density dependent potential-shifts
#[derive(Debug, Clone)]
pub struct Potential {
    pub grad: bool,
    pub nspin: usize,
    pub nat: usize,
    pub nsh: usize,
    pub nao: usize,
    pub vat: Array2<Real>,
    pub vsh: Array2<Real>,
    pub vao: Array2<Real>,
    pub vdp: Array3<Real>,
    pub vqp: Array3<Real>,
    pub dvatdr: Option<Array4<Real>>,
    pub dvat_dl: Option<Array4<Real>>,
    pub dvshdr: Option<Array4<Real>>,
    pub dvsh_dl: Option<Array4<Real>>,
}

impl Default for Potential {
    fn default() -> Self {
        Self {
            grad: false,
            nspin: 0,
            nat: 0,
            nsh: 0,
            nao: 0,
            vat: Array2::zeros((0, 0)),
            vsh: Array2::zeros((0, 0)),
            vao: Array2::zeros((0, 0)),
            vdp: Array3::zeros((0, 0, 0)),
            vqp: Array3::zeros((0, 0, 0)),
            dvatdr: None,
            dvat_dl: None,
            dvshdr: None,
            dvsh_dl: None,
        }
    }
}

impl Potential {
    /// Create a new potential object
    pub fn new(mol: &Structure, bas: &BasisSet, nspin: usize, grad: bool) -> Self {
        let nat = mol.natoms;
        let nsh = bas.nsh;
        let nao = bas.nao;

        let vat = Array2::zeros((nat, nspin));
        let vsh = Array2::zeros((nsh, nspin));
        let vao = Array2::zeros((nao, nspin));
        let vdp = Array3::zeros((3, nat, nspin));
        let vqp = Array3::zeros((6, nat, nspin));

        let (dvatdr, dvat_dl, dvshdr, dvsh_dl) = if grad {
            (
                Some(Array4::zeros((3, nat, nat, nspin))),
                Some(Array4::zeros((3, 3, nat, nspin))),
                Some(Array4::zeros((3, nat, nsh, nspin))),
                Some(Array4::zeros((3, 3, nsh, nspin))),
            )
        } else {
            (None, None, None, None)
        };

        Self {
            grad,
            nspin,
            nat,
            nsh,
            nao,
            vat,
            vsh,
            vao,
            vdp,
            vqp,
            dvatdr,
            dvat_dl,
            dvshdr,
            dvsh_dl,
        }
    }

    /// Reset the density dependent potential
    pub fn reset(&mut self) {
        self.vat.fill(0.0);
        self.vsh.fill(0.0);
        self.vao.fill(0.0);
        self.vdp.fill(0.0);
        self.vqp.fill(0.0);

        if self.grad {
            if let Some(ref mut dvatdr) = self.dvatdr {
                dvatdr.fill(0.0);
            }
            if let Some(ref mut dvat_dl) = self.dvat_dl {
                dvat_dl.fill(0.0);
            }
            if let Some(ref mut dvshdr) = self.dvshdr {
                dvshdr.fill(0.0);
            }
            if let Some(ref mut dvsh_dl) = self.dvsh_dl {
                dvsh_dl.fill(0.0);
            }
        }
    }
}

/// Create a new potential object (convenience function)
pub fn new_potential(mol: &Structure, bas: &BasisSet, nspin: usize, grad: bool) -> Potential {
    Potential::new(mol, bas, nspin, grad)
}

/// Convert from charge-magnetization representation to up-down representation
pub fn magnet_to_updown(h1: &mut Array3<Real>) {
    let nspin = h1.shape()[2];
    if nspin == 2 {
        let nao = h1.shape()[0];
        for i in 0..nao {
            for j in 0..nao {
                let charge = h1[[i, j, 0]];
                let magnet = h1[[i, j, 1]];
                let up = 0.5 * (charge + magnet);
                let down = up - magnet;
                h1[[i, j, 0]] = up;
                h1[[i, j, 1]] = down;
            }
        }
    }
}

/// Convert from up-down representation to charge-magnetization representation
pub fn updown_to_magnet(h1: &mut Array3<Real>) {
    let nspin = h1.shape()[2];
    if nspin == 2 {
        let nao = h1.shape()[0];
        for i in 0..nao {
            for j in 0..nao {
                let up = h1[[i, j, 0]];
                let down = h1[[i, j, 1]];
                let charge = up + down;
                let magnet = up - down;
                h1[[i, j, 0]] = charge;
                h1[[i, j, 1]] = magnet;
            }
        }
    }
}

/// Build Coulomb potential from charge interactions
pub fn build_coulomb_potential(
    structure: &Structure,
    charges: &[Real],
    gamma_matrix: &Array2<Real>,
) -> Potential {
    let nat = structure.natoms;
    let nspin = 1;

    let mut vat = Array2::zeros((nat, nspin));
    for iat in 0..nat {
        let mut pot_val = 0.0;
        for jat in 0..nat {
            pot_val += gamma_matrix[[iat, jat]] * charges[jat];
        }
        vat[[iat, 0]] = pot_val;
    }

    Potential {
        grad: false,
        nspin,
        nat,
        nsh: 0,
        nao: 0,
        vat,
        vsh: Array2::zeros((0, nspin)),
        vao: Array2::zeros((0, nspin)),
        vdp: Array3::zeros((3, nat, nspin)),
        vqp: Array3::zeros((6, nat, nspin)),
        dvatdr: None,
        dvat_dl: None,
        dvshdr: None,
        dvsh_dl: None,
    }
}

/// Potential builder for accumulating different potential contributions
#[derive(Debug)]
pub struct PotentialBuilder {
    potential: Potential,
    types: Vec<PotentialType>,
}

impl PotentialBuilder {
    pub fn new(mol: &Structure, bas: &BasisSet, nspin: usize, grad: bool) -> Self {
        Self {
            potential: Potential::new(mol, bas, nspin, grad),
            types: Vec::new(),
        }
    }

    pub fn potential(&self) -> &Potential {
        &self.potential
    }
    pub fn potential_mut(&mut self) -> &mut Potential {
        &mut self.potential
    }

    pub fn add_coulomb(&mut self, coulomb_pot: &Potential) {
        self.potential.vat += &coulomb_pot.vat;
        self.potential.vdp += &coulomb_pot.vdp;
        self.potential.vqp += &coulomb_pot.vqp;
        if !self.types.contains(&PotentialType::Coulomb) {
            self.types.push(PotentialType::Coulomb);
        }
    }

    pub fn add_dispersion(&mut self, disp_pot: &Potential) {
        self.potential.vat += &disp_pot.vat;
        if !self.types.contains(&PotentialType::Dispersion) {
            self.types.push(PotentialType::Dispersion);
        }
    }

    pub fn add_repulsion(&mut self, rep_pot: &Potential) {
        self.potential.vat += &rep_pot.vat;
        if !self.types.contains(&PotentialType::Repulsion) {
            self.types.push(PotentialType::Repulsion);
        }
    }

    pub fn add_xc(&mut self, xc_pot: &Potential) {
        self.potential.vat += &xc_pot.vat;
        self.potential.vsh += &xc_pot.vsh;
        self.potential.vao += &xc_pot.vao;
        if !self.types.contains(&PotentialType::XC) {
            self.types.push(PotentialType::XC);
        }
    }

    pub fn build(self) -> Potential {
        self.potential
    }
    pub fn types(&self) -> &[PotentialType] {
        &self.types
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mctc::io::{Element, Structure};
    use nalgebra::Point3;

    fn create_h2_structure() -> Structure {
        let elements = vec![Element::Hydrogen, Element::Hydrogen];
        let positions = vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.4, 0.0, 0.0)];
        Structure::new(elements, positions).unwrap()
    }

    #[test]
    fn test_potential_new() {
        let structure = create_h2_structure();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let pot = Potential::new(&structure, &basis, 1, false);

        assert_eq!(pot.nat, 2);
        assert_eq!(pot.nsh, basis.nsh);
        assert_eq!(pot.nao, basis.nao);
        assert_eq!(pot.nspin, 1);
        assert!(!pot.grad);
    }

    #[test]
    fn test_potential_reset() {
        let structure = create_h2_structure();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let mut pot = Potential::new(&structure, &basis, 1, false);

        pot.vat[[0, 0]] = 1.0;
        pot.reset();

        assert!(pot.vat.iter().all(|&x| x == 0.0));
    }

    #[test]
    fn test_magnet_to_updown_2spin() {
        let mut h1 = Array3::from_elem((2, 2, 2), 0.0);
        h1[[0, 0, 0]] = 2.0;
        h1[[0, 0, 1]] = 0.5;

        magnet_to_updown(&mut h1);

        assert!((h1[[0, 0, 0]] - 1.25).abs() < 1e-10);
        assert!((h1[[0, 0, 1]] - 0.75).abs() < 1e-10);
    }

    #[test]
    fn test_build_coulomb_potential() {
        let structure = create_h2_structure();
        let charges = vec![0.5, -0.5];
        let gamma = Array2::from_shape_vec((2, 2), vec![0.5, 0.3, 0.3, 0.5]).unwrap();

        let pot = build_coulomb_potential(&structure, &charges, &gamma);

        assert!((pot.vat[[0, 0]] - 0.1).abs() < 1e-10);
        assert!((pot.vat[[1, 0]] + 0.1).abs() < 1e-10);
    }

    #[test]
    fn test_potential_builder() {
        let structure = create_h2_structure();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let builder = PotentialBuilder::new(&structure, &basis, 1, false);
        let pot = builder.build();

        assert_eq!(pot.nat, 2);
        assert_eq!(pot.nspin, 1);
    }
}
