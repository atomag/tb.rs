//! CEH-specific Coulomb implementation
//!
//! This module implements the Coulomb interaction for CEH (Charge Extended Hückel)
//! matching the Fortran reference implementation exactly.
//!
//! Reference: tblite/src/tblite/coulomb/charge/effective.f90

use mctc::env::Real;
use mctc::io::Structure;
use ndarray::{Array1, Array2, Array4};

/// CEH Coulomb interaction with full matrix construction
///
/// This matches the Fortran effective_coulomb type for atom-resolved CEH.
#[derive(Debug, Clone)]
pub struct CehCoulomb {
    /// Coulomb kernel exponent (gexp=1.0 for Mataga-Nishimoto)
    pub gexp: Real,
    /// Long-range cutoff
    pub rcut: Real,
    /// Hubbard parameters [1, 1, ntyp, ntyp] for atom-resolved
    pub hubbard: Array4<Real>,
    /// Atom type mapping [nat]
    pub atom_types: Vec<usize>,
    /// Number of unique element types
    pub ntyp: usize,
}

impl CehCoulomb {
    /// Create a new CEH Coulomb interaction
    pub fn new(gexp: Real, rcut: Real, hubbard: Array4<Real>, atom_types: Vec<usize>) -> Self {
        let ntyp = hubbard.shape()[2];
        Self {
            gexp,
            rcut,
            hubbard,
            atom_types,
            ntyp,
        }
    }

    /// Build the Coulomb matrix (amat)
    ///
    /// Reference: get_amat_0d in effective.f90
    pub fn build_coulomb_matrix(&self, structure: &Structure) -> Array2<Real> {
        let nat = structure.natoms;
        let mut amat = Array2::zeros((nat, nat));

        // Off-diagonal elements (i != j)
        for iat in 0..nat {
            let izp = self.atom_types[iat];

            for jat in 0..iat {
                let jzp = self.atom_types[jat];

                // Distance between atoms
                let r_vec = structure.positions[iat] - structure.positions[jat];
                let r = r_vec.norm();

                // Apply long-range cutoff
                if r > self.rcut {
                    continue;
                }

                // Get averaged Hubbard parameter for this pair
                // hubbard is [1, 1, ntyp, ntyp], use [0, 0, jzp, izp]
                let gam = self.hubbard[(0, 0, jzp, izp)];

                // Compute gamma using Mataga-Nishimoto formula
                let gamma = self.gamma(r, gam);

                // Symmetric matrix
                amat[(jat, iat)] = gamma;
                amat[(iat, jat)] = gamma;
            }
        }

        // Diagonal elements (on-site)
        for iat in 0..nat {
            let izp = self.atom_types[iat];
            // On-site: just the Hubbard parameter
            amat[(iat, iat)] = self.hubbard[(0, 0, izp, izp)];
        }

        amat
    }

    /// Compute gamma using the kernel formula
    ///
    /// For gexp=1.0 (Mataga-Nishimoto): gamma = 1 / (r + 1/gam)
    fn gamma(&self, r: Real, gam: Real) -> Real {
        if r < 1e-10 {
            // On-site: return Hubbard parameter directly
            return gam;
        }

        if (self.gexp - 1.0).abs() < 1e-10 {
            // Mataga-Nishimoto kernel
            // gamma = 1 / (r + 1/gam) = gam / (1 + r*gam)
            1.0 / (r + 1.0 / gam)
        } else {
            // Klopman-Ohno kernel (gexp=2.0)
            // gamma = 1 / sqrt(r^2 + 1/gam^2)
            1.0 / (r * r + 1.0 / (gam * gam)).sqrt()
        }
    }

    /// Compute Coulomb potential: V = A * q
    ///
    /// Reference: get_potential in type.f90
    pub fn potential(&self, charges: &[Real], structure: &Structure) -> Vec<Real> {
        let amat = self.build_coulomb_matrix(structure);
        let nat = structure.natoms;
        let mut potential = vec![0.0; nat];

        // Matrix-vector product: V_i = sum_j A_ij * q_j
        for i in 0..nat {
            let mut sum = 0.0;
            for j in 0..nat {
                sum += amat[(i, j)] * charges[j];
            }
            potential[i] = sum;
        }

        potential
    }

    /// Compute Coulomb energy: E = 0.5 * q^T * A * q
    ///
    /// Reference: get_energy in type.f90
    pub fn energy(&self, charges: &[Real], structure: &Structure) -> Real {
        let amat = self.build_coulomb_matrix(structure);
        let nat = structure.natoms;
        let mut energy = 0.0;

        // E = 0.5 * sum_i q_i * V_i = 0.5 * sum_{i,j} q_i * A_ij * q_j
        for i in 0..nat {
            for j in 0..nat {
                energy += charges[i] * amat[(i, j)] * charges[j];
            }
        }
        energy * 0.5
    }

    /// Compute Coulomb energy and potential together
    ///
    /// Returns (energy, potential)
    pub fn energy_and_potential(
        &self,
        charges: &[Real],
        structure: &Structure,
    ) -> (Real, Vec<Real>) {
        let amat = self.build_coulomb_matrix(structure);
        let nat = structure.natoms;

        // Compute potential: V_i = sum_j A_ij * q_j
        let mut potential = vec![0.0; nat];
        for i in 0..nat {
            let mut sum = 0.0;
            for j in 0..nat {
                sum += amat[(i, j)] * charges[j];
            }
            potential[i] = sum;
        }

        // Compute energy: E = 0.5 * sum_i q_i * V_i
        let mut energy = 0.0;
        for i in 0..nat {
            energy += charges[i] * potential[i];
        }
        energy *= 0.5;

        (energy, potential)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mctc::io::Element;
    use nalgebra::Point3;

    fn make_lih_structure() -> Structure {
        let elements = vec![Element::Lithium, Element::Hydrogen];
        let positions = vec![
            Point3::new(0.0, 0.0, -1.50796743897235),
            Point3::new(0.0, 0.0, 1.50796743897235),
        ];
        Structure::new(elements, positions).unwrap()
    }

    #[test]
    fn test_ceh_coulomb_mataga_nishimoto() {
        // LiH test with CEH parameters
        let structure = make_lih_structure();

        // Hubbard parameters: Li=0.1745, H=0.4726
        let hubbard_li = 0.17452888;
        let hubbard_h = 0.47259288;
        let avg = 0.5 * (hubbard_li + hubbard_h); // 0.32356088

        // Create hubbard array [1, 1, 2, 2]
        let mut hubbard = Array4::zeros((1, 1, 2, 2));
        hubbard[(0, 0, 0, 0)] = hubbard_li;
        hubbard[(0, 0, 1, 1)] = hubbard_h;
        hubbard[(0, 0, 0, 1)] = avg;
        hubbard[(0, 0, 1, 0)] = avg;

        let coulomb = CehCoulomb::new(
            1.0,  // gexp=1.0 for Mataga-Nishimoto
            40.0, // rcut
            hubbard,
            vec![0, 1], // atom_types: Li=0, H=1
        );

        // Build Coulomb matrix
        let amat = coulomb.build_coulomb_matrix(&structure);

        // Check diagonal elements (on-site)
        assert!(
            (amat[(0, 0)] - hubbard_li).abs() < 1e-6,
            "Li on-site should be hubbard_li"
        );
        assert!(
            (amat[(1, 1)] - hubbard_h).abs() < 1e-6,
            "H on-site should be hubbard_h"
        );

        // Check off-diagonal element
        let r_lih = 3.0159348779447; // Distance in Bohr
        let expected_gamma = 1.0 / (r_lih + 1.0 / avg);
        assert!(
            (amat[(0, 1)] - expected_gamma).abs() < 1e-6,
            "Li-H gamma mismatch"
        );
        assert!(
            (amat[(1, 0)] - expected_gamma).abs() < 1e-6,
            "H-Li gamma mismatch"
        );
    }

    #[test]
    fn test_ceh_coulomb_energy() {
        let structure = make_lih_structure();

        let hubbard_li = 0.17452888;
        let hubbard_h = 0.47259288;
        let avg = 0.5 * (hubbard_li + hubbard_h);

        let mut hubbard = Array4::zeros((1, 1, 2, 2));
        hubbard[(0, 0, 0, 0)] = hubbard_li;
        hubbard[(0, 0, 1, 1)] = hubbard_h;
        hubbard[(0, 0, 0, 1)] = avg;
        hubbard[(0, 0, 1, 0)] = avg;

        let coulomb = CehCoulomb::new(1.0, 40.0, hubbard, vec![0, 1]);

        // Test with q = [0.5, -0.5]
        let charges = vec![0.5, -0.5];
        let (energy, potential) = coulomb.energy_and_potential(&charges, &structure);

        // Energy should be finite
        assert!(energy.is_finite());

        // Potential should have opposite signs for opposite charges
        assert!(potential[0] * potential[1] < 0.0 || potential[1] == 0.0);
    }
}
