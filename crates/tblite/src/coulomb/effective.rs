use ndarray::Array1;
use nalgebra::{Point3, Vector3};

use crate::coulomb::charge::ChargeCoulomb;
use crate::coulomb::multipole::MultipoleCoulomb;
use crate::wavefunction::Wavefunction;
use mctc::io::Structure;

/// Effective Coulomb operator for xTB
///
/// Combines charge and multipole interactions with appropriate damping
pub struct EffectiveCoulomb {
    pub charge: ChargeCoulomb,
    pub multipole: Option<MultipoleCoulomb>,
    /// Use multipole expansion for interactions beyond this distance
    pub multipole_cutoff: f64,
}

impl EffectiveCoulomb {
    /// Create from GFN2 parameters
    pub fn from_gfn2() -> Self {
        Self {
            charge: ChargeCoulomb::from_gfn2(),
            multipole: Some(MultipoleCoulomb::from_gfn2()),
            multipole_cutoff: 15.0,  // Bohr
        }
    }

    /// Compute total Coulomb energy
    pub fn energy(&self, wfn: &Wavefunction, structure: &Structure) -> f64 {
        // Sum charge-charge interactions
        let mut energy = self.charge.energy(wfn.qat[0].as_slice().unwrap(), &structure.positions);

        // Add multipole contributions if available
        if let Some(ref mp) = self.multipole {
            energy += mp.total_multipole_energy(
                wfn.qat[0].as_slice().unwrap(),
                &(0..structure.natoms).map(|j| {
                    Vector3::new(wfn.dpat[0][(0, j)], wfn.dpat[0][(1, j)], wfn.dpat[0][(2, j)])
                }).collect::<Vec<_>>(),
                &structure.positions,
            );
        }

        energy
    }

    /// Get Coulomb potential at each atom for SCF
    pub fn potential(&self, wfn: &Wavefunction, structure: &Structure) -> Array1<f64> {
        let pot_vec = self.charge.potential(wfn.qat[0].as_slice().unwrap(), &structure.positions);
        Array1::from_vec(pot_vec)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::{Point3, Vector3};

    #[test]
    fn test_effective_coulomb_creation() {
        let coulomb = EffectiveCoulomb::from_gfn2();
        assert!((coulomb.charge.cutoff - 40.0).abs() < 1e-8);
        assert!((coulomb.charge.damp - 2.0).abs() < 1e-8);
        assert!(coulomb.multipole.is_some());
        assert!((coulomb.multipole_cutoff - 15.0).abs() < 1e-8);
    }
}
