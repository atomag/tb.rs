//! Integral storage type
//!
//! Reference: tblite/src/tblite/integral/type.f90

use crate::env::Real;
use ndarray::Array2;

/// Storage for computed integrals
#[derive(Debug, Clone)]
pub struct IntegralStorage {
    /// Overlap integrals
    pub overlap: Array2<Real>,
    /// Hamiltonian integrals
    pub hamiltonian: Array2<Real>,
    /// Dipole integrals [x, y, z]
    pub dipole: Option<[Array2<Real>; 3]>,
    /// Quadrupole integrals [xx, xy, xz, yy, yz, zz]
    pub quadrupole: Option<[Array2<Real>; 6]>,
}

impl IntegralStorage {
    /// Create new integral storage
    pub fn new(nao: usize) -> Self {
        Self {
            overlap: Array2::zeros((nao, nao)),
            hamiltonian: Array2::zeros((nao, nao)),
            dipole: None,
            quadrupole: None,
        }
    }
}
