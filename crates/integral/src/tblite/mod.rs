//! tblite-compatible contracted Gaussian (CGTO) one-electron integral kernels.
//!
//! Shared by `ctb.rs` (`tb`) and `qc.rs` (`integral`) so both workspaces use a single
//! Layer-0 integral crate without circular dependencies.

pub type Real = f64;

/// Double factorial table `(2n-1)!!` from `tblite/src/tblite/basis/slater.f90`.
pub const DF_FACTORIAL: [f64; 8] = [1.0, 1.0, 3.0, 15.0, 105.0, 945.0, 10395.0, 135135.0];

/// Contracted Gaussian Type Orbital (CGTO)
///
/// Reference: `tblite/src/tblite/basis/cgto.f90` (`cgto_type`)
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Cgto {
    /// Angular momentum (0=s, 1=p, 2=d, etc.)
    pub angular: usize,
    /// Number of primitive Gaussians
    pub nprim: usize,
    /// Exponents (alpha)
    pub exponents: Vec<Real>,
    /// Contraction coefficients
    pub coefficients: Vec<Real>,
    /// Shell polynomial coefficient (gamma) for CEH Hamiltonian
    pub gamma: Real,
}

impl Cgto {
    /// Normalizes CGTO coefficients
    pub fn normalize(&mut self) {
        let mut norm: Real = 0.0;
        let l = self.angular as Real;
        for i in 0..self.nprim {
            for j in 0..self.nprim {
                let ai = self.exponents[i];
                let aj = self.exponents[j];
                let cij = self.coefficients[i] * self.coefficients[j];
                let sij = (2.0 * (ai * aj).sqrt() / (ai + aj)).powf(l + 1.5);
                norm += cij * sij;
            }
        }
        if norm > 0.0 {
            let factor = 1.0 / norm.sqrt();
            for c in &mut self.coefficients {
                *c *= factor;
            }
        }
    }
}

pub mod dipole;
pub mod kinetic;
#[allow(clippy::needless_borrow)]
pub mod multipole;
#[allow(clippy::needless_borrow)]
pub mod multipole_grad;
pub mod nuclear;
pub mod overlap;
pub mod quadrupole;
pub mod recurrence;
pub mod trafo;
pub mod r#type;

pub use dipole::DipoleIntegrals;
pub use kinetic::KineticIntegrals;
pub use multipole::{MultipoleCgtoWorkspace, MultipoleIntegrals};
pub use overlap::OverlapIntegrals;
pub use quadrupole::QuadrupoleIntegrals;
pub use r#type::IntegralStorage;
