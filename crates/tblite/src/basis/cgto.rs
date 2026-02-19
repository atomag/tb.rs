//! Contracted Gaussian Type Orbitals
//!
//! Reference: tblite/src/tblite/basis/cgto.f90

use crate::env::Real;

/// Contracted Gaussian Type Orbital
#[derive(Debug, Clone)]
pub struct CGTO {
    /// Angular momentum (0=s, 1=p, 2=d)
    pub l: usize,
    /// Number of primitives
    pub nprim: usize,
    /// Exponents
    pub alpha: Vec<Real>,
    /// Contraction coefficients
    pub coeff: Vec<Real>,
}

impl CGTO {
    /// Create new CGTO
    pub fn new(l: usize, nprim: usize) -> Self {
        Self {
            l,
            nprim,
            alpha: vec![0.0; nprim],
            coeff: vec![0.0; nprim],
        }
    }

    /// Normalize the contraction
    pub fn normalize(&mut self) {
        // Simplified normalization
        let norm: Real = self.coeff.iter().map(|&c| c * c).sum();
        if norm > 0.0 {
            let factor = 1.0 / norm.sqrt();
            for c in &mut self.coeff {
                *c *= factor;
            }
        }
    }
}
