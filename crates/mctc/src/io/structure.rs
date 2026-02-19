//! Molecular structure representation

use super::Element;
use crate::env::{Error, Real, Result};
use nalgebra::{Point3, Vector3, Matrix3};

/// Periodic boundary conditions
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PeriodicBoundary {
    /// No periodicity (molecule)
    None,
    /// 1D periodicity (chain)
    Chain,
    /// 2D periodicity (slab)
    Slab,
    /// 3D periodicity (bulk)
    Bulk,
}

impl Default for PeriodicBoundary {
    fn default() -> Self {
        Self::None
    }
}

/// Lattice vectors for periodic systems
#[derive(Debug, Clone, PartialEq)]
pub struct Lattice {
    /// Lattice vectors as columns [a, b, c]
    pub vectors: Matrix3<Real>,
    /// Reciprocal lattice vectors
    pub reciprocal: Matrix3<Real>,
    /// Cell volume
    pub volume: Real,
}

impl Lattice {
    /// Create lattice from primitive vectors
    pub fn new(vectors: Matrix3<Real>) -> Self {
        // Calculate determinant of 3x3 matrix manually
        let a1 = vectors[(0, 0)];
        let a2 = vectors[(0, 1)];
        let a3 = vectors[(0, 2)];
        let b1 = vectors[(1, 0)];
        let b2 = vectors[(1, 1)];
        let b3 = vectors[(1, 2)];
        let c1 = vectors[(2, 0)];
        let c2 = vectors[(2, 1)];
        let c3 = vectors[(2, 2)];
        let volume = (a1*(b2*c3 - b3*c2) - a2*(b1*c3 - b3*c1) + a3*(b1*c2 - b2*c1)).abs();

        // Calculate matrix inverse manually for 3x3
        let inv_det = 1.0 / (a1*(b2*c3 - b3*c2) - a2*(b1*c3 - b3*c1) + a3*(b1*c2 - b2*c1));
        let mut inv = Matrix3::zeros();
        inv[(0, 0)] = inv_det * (b2*c3 - b3*c2);
        inv[(0, 1)] = inv_det * (a3*c2 - a2*c3);
        inv[(0, 2)] = inv_det * (a2*b3 - a3*b2);
        inv[(1, 0)] = inv_det * (b3*c1 - b1*c3);
        inv[(1, 1)] = inv_det * (a1*c3 - a3*c1);
        inv[(1, 2)] = inv_det * (a3*b1 - a1*b3);
        inv[(2, 0)] = inv_det * (b1*c2 - b2*c1);
        inv[(2, 1)] = inv_det * (a2*c1 - a1*c2);
        inv[(2, 2)] = inv_det * (a1*b2 - a2*b1);

        let reciprocal = 2.0 * std::f64::consts::PI * inv.transpose();

        Self {
            vectors,
            reciprocal,
            volume,
        }
    }

    /// Check if lattice is defined
    pub fn is_periodic(&self) -> bool {
        self.volume > 0.0
    }
}

/// Molecular structure
#[derive(Debug, Clone, PartialEq)]
pub struct Structure {
    /// Number of atoms
    pub natoms: usize,
    /// Atomic numbers
    pub elements: Vec<Element>,
    /// Cartesian coordinates (in Bohr)
    pub positions: Vec<Point3<Real>>,
    /// Lattice for periodic systems
    pub lattice: Option<Lattice>,
    /// Periodic boundary conditions
    pub periodic: PeriodicBoundary,
    /// Atomic charges (if available)
    pub charges: Option<Vec<Real>>,
    /// Total charge
    pub total_charge: Real,
    /// Number of unpaired electrons
    pub num_unpaired: usize,
}

impl Default for Structure {
    fn default() -> Self {
        Self {
            natoms: 0,
            elements: Vec::new(),
            positions: Vec::new(),
            lattice: None,
            periodic: PeriodicBoundary::None,
            charges: None,
            total_charge: 0.0,
            num_unpaired: 0,
        }
    }
}

impl Structure {
    /// Create a new molecular structure
    pub fn new(
        elements: Vec<Element>,
        positions: Vec<Point3<Real>>,
    ) -> Result<Self> {
        if elements.len() != positions.len() {
            return Err(Error::InvalidInput(
                "Number of elements must match number of positions".to_string()
            ));
        }

        let natoms = elements.len();

        Ok(Self {
            natoms,
            elements,
            positions,
            lattice: None,
            periodic: PeriodicBoundary::None,
            charges: None,
            total_charge: 0.0,
            num_unpaired: 0,
        })
    }

    /// Set periodic boundary conditions with lattice
    pub fn with_lattice(mut self, lattice: Lattice, periodic: PeriodicBoundary) -> Self {
        self.lattice = Some(lattice);
        self.periodic = periodic;
        self
    }

    /// Get number of electrons (for neutral system)
    pub fn nelectrons(&self) -> usize {
        self.elements.iter()
            .map(|e| e.atomic_number() as usize)
            .sum::<usize>() - self.total_charge as usize
    }

    /// Calculate center of mass
    pub fn center_of_mass(&self) -> Point3<Real> {
        let total_mass: Real = self.elements.iter()
            .map(|e| e.mass())
            .sum();

        let weighted_sum: Vector3<Real> = self.elements.iter()
            .zip(self.positions.iter())
            .map(|(e, p)| e.mass() * p.coords)
            .sum();

        Point3::from(weighted_sum / total_mass)
    }

    /// Calculate distance matrix
    pub fn distance_matrix(&self) -> ndarray::Array2<Real> {
        let n = self.natoms;
        let mut dist = ndarray::Array2::zeros((n, n));

        for i in 0..n {
            for j in (i+1)..n {
                let dx = self.positions[i].x - self.positions[j].x;
                let dy = self.positions[i].y - self.positions[j].y;
                let dz = self.positions[i].z - self.positions[j].z;
                let d = (dx*dx + dy*dy + dz*dz).sqrt();
                dist[[i, j]] = d;
                dist[[j, i]] = d;
            }
        }

        dist
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_structure_creation() {
        let elements = vec![Element::Hydrogen, Element::Hydrogen];
        let positions = vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.74, 0.0, 0.0),
        ];

        let structure = Structure::new(elements, positions).unwrap();
        assert_eq!(structure.natoms, 2);
    }

    #[test]
    fn test_nelectrons() {
        let elements = vec![Element::Hydrogen, Element::Oxygen];
        let positions = vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.96, 0.0, 0.0),
        ];

        let structure = Structure::new(elements, positions).unwrap();
        assert_eq!(structure.nelectrons(), 1 + 8); // H + O = 9 electrons
    }

    #[test]
    fn test_nelectrons_with_charge() {
        let mut elements = vec![Element::Hydrogen, Element::Oxygen];
        let positions = vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.96, 0.0, 0.0),
        ];

        let mut structure = Structure::new(elements, positions).unwrap();
        structure.total_charge = 1.0; // Positive charge, subtract 1 electron
        assert_eq!(structure.nelectrons(), (1 + 8) - 1); // 8 electrons
    }

    #[test]
    fn test_center_of_mass() {
        let elements = vec![Element::Hydrogen, Element::Oxygen];
        let positions = vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(1.0, 0.0, 0.0),
        ];

        let structure = Structure::new(elements, positions).unwrap();
        let com = structure.center_of_mass();

        // H mass: ~1.008, O mass: ~15.999
        let expected_x = (1.008 * 0.0 + 15.999 * 1.0) / (1.008 + 15.999);
        assert!((com.x - expected_x).abs() < 1e-10);
        assert!((com.y - 0.0).abs() < 1e-10);
        assert!((com.z - 0.0).abs() < 1e-10);
    }

    #[test]
    fn test_distance_matrix() {
        let elements = vec![Element::Hydrogen, Element::Hydrogen];
        let positions = vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(1.0, 0.0, 0.0),
        ];

        let structure = Structure::new(elements, positions).unwrap();
        let dist = structure.distance_matrix();

        assert!((dist[[0, 1]] - 1.0).abs() < 1e-10);
        assert!((dist[[1, 0]] - 1.0).abs() < 1e-10);
        assert!((dist[[0, 0]] - 0.0).abs() < 1e-10);
        assert!((dist[[1, 1]] - 0.0).abs() < 1e-10);
    }

    #[test]
    fn test_distance_matrix_3d() {
        let elements = vec![Element::Hydrogen, Element::Oxygen, Element::Carbon];
        let positions = vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(1.0, 0.0, 0.0),
            Point3::new(0.0, 1.0, 1.0),
        ];

        let structure = Structure::new(elements, positions).unwrap();
        let dist = structure.distance_matrix();

        assert!((dist[[0, 1]] - 1.0).abs() < 1e-10);
        assert!((dist[[1, 2]] - (3.0_f64).sqrt()).abs() < 1e-10);
        assert!((dist[[0, 2]] - (2.0_f64).sqrt()).abs() < 1e-10);
    }
}
