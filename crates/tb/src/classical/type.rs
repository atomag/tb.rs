use crate::container::ContainerCache;
use mctc::env::Real;
use mctc::io::Structure;
use ndarray::Array2;

/// Trait for classical corrections (halogen, hydrogen bonding, etc.)
pub trait ClassicalType {
    /// Get total energy contribution from the classical correction
    fn get_energy(&self, structure: &Structure, cache: &mut ContainerCache) -> Real;

    /// Get gradient contribution from the classical correction
    fn get_gradient(&self, structure: &Structure, cache: &mut ContainerCache) -> Array2<Real>;

    /// Get potential energy contributions (per atom or per interaction)
    fn get_potential(&self, structure: &Structure, cache: &mut ContainerCache) -> Vec<Real>;
}

impl ClassicalType for crate::classical::HalogenCorrection {
    fn get_energy(&self, structure: &Structure, cache: &mut ContainerCache) -> Real {
        let mut energies = vec![0.0; structure.natoms];
        self.get_engrad(structure, cache, &mut energies, None, None);
        energies.iter().sum()
    }

    fn get_gradient(&self, structure: &Structure, cache: &mut ContainerCache) -> Array2<Real> {
        let mut gradient = Array2::zeros((structure.natoms, 3));
        let mut energies = vec![0.0; structure.natoms];
        self.get_engrad(structure, cache, &mut energies, Some(&mut gradient), None);
        gradient
    }

    fn get_potential(&self, structure: &Structure, cache: &mut ContainerCache) -> Vec<Real> {
        let mut energies = vec![0.0; structure.natoms];
        self.get_engrad(structure, cache, &mut energies, None, None);
        energies
    }
}
