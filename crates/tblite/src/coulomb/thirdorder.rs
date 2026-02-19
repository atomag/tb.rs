use ndarray::Array1;
use mctc::io::Structure;

use crate::wavefunction::Wavefunction;
use crate::scf::potential::Potential;
use crate::scf::info::ScfInfo;

/// Onsite third-order electrostatic interaction
///
/// Provides an onsite correction for third-order charge expansion, supporting both
/// atom-resolved and shell-resolved contributions
pub struct ThirdOrderInteraction {
    /// Whether the third order contribution is shell-dependent
    pub shell_resolved: bool,
    /// Number of shell for each atom
    pub nsh_at: Vec<usize>,
    /// Shell offset for each atom
    pub ish_at: Vec<usize>,
    /// Hubbard derivatives for each species
    pub hubbard_derivs: Vec<Vec<f64>>,
}

impl ThirdOrderInteraction {
    /// Create new third-order interaction from Hubbard derivatives
    ///
    /// # Arguments
    /// * `structure` - Molecular structure
    /// * `hubbard_derivs` - Hubbard derivatives for each species (shell, species)
    /// * `nshell` - Number of shells for each species (optional, for shell-resolved interactions)
    pub fn new(
        structure: &Structure,
        hubbard_derivs: Vec<Vec<f64>>,
        nshell: Option<&[usize]>,
    ) -> Self {
        let shell_resolved = nshell.is_some();

        let (nsh_at, ish_at) = if let Some(nshell) = nshell {
            let mut nsh_at = Vec::with_capacity(structure.natoms);
            let mut ish_at = Vec::with_capacity(structure.natoms);
            let mut ind = 0;

            for (iat, element) in structure.elements.iter().enumerate() {
                let izp = element.atomic_number() as usize - 1; // Species index (0-based)
                nsh_at.push(nshell[izp]);
                ish_at.push(ind);
                ind += nshell[izp];
            }

            (nsh_at, ish_at)
        } else {
            (Vec::new(), Vec::new())
        };

        Self {
            shell_resolved,
            nsh_at,
            ish_at,
            hubbard_derivs,
        }
    }

    /// Compute total third-order energy
    pub fn energy(&self, wfn: &Wavefunction, structure: &Structure, energies: &mut Vec<f64>) {
        if self.shell_resolved {
            for iat in 0..structure.natoms {
                let izp = structure.elements[iat].atomic_number() as usize - 1;
                let ii = self.ish_at[iat];

                for ish in 0..self.nsh_at[iat] {
                    let q = wfn.qsh[0][ii + ish];
                    energies[iat] += q.powi(3) * self.hubbard_derivs[izp][ish] / 3.0;
                }
            }
        } else {
            for iat in 0..structure.natoms {
                let izp = structure.elements[iat].atomic_number() as usize - 1;
                let q = wfn.qat[0][iat];
                energies[iat] += q.powi(3) * self.hubbard_derivs[izp][0] / 3.0;
            }
        }
    }

    /// Compute charge dependent potential shift from third-order interaction
    pub fn potential(&self, wfn: &Wavefunction, structure: &Structure, pot: &mut Potential) {
        if self.shell_resolved {
            for iat in 0..structure.natoms {
                let izp = structure.elements[iat].atomic_number() as usize - 1;
                let ii = self.ish_at[iat];

                for ish in 0..self.nsh_at[iat] {
                    let q = wfn.qsh[0][ii + ish];
                    pot.vsh[0][ii + ish] += q.powi(2) * self.hubbard_derivs[izp][ish];
                }
            }
        } else {
            for iat in 0..structure.natoms {
                let izp = structure.elements[iat].atomic_number() as usize - 1;
                let q = wfn.qat[0][iat];
                pot.vat[0][iat] += q.powi(2) * self.hubbard_derivs[izp][0];
            }
        }
    }

    /// Compute gradient of charge dependent potential shift
    pub fn potential_gradient(&self, wfn: &Wavefunction, structure: &Structure, pot: &mut Potential) {
        if self.shell_resolved {
            for iat in 0..structure.natoms {
                let izp = structure.elements[iat].atomic_number() as usize - 1;
                let ii = self.ish_at[iat];

                for ish in 0..self.nsh_at[iat] {
                    let q = wfn.qsh[0][ii + ish];
                    let dqdr = &wfn.dqshdr[0];
                    let dqdL = &wfn.dqshdL[0];

                    let factor = 2.0 * q * self.hubbard_derivs[izp][ish];
                    for ixyz in 0..3 {
                        for jat in 0..structure.natoms {
                            pot.dvshdr[0][(ixyz, jat, ii + ish)] += factor * dqdr[(ixyz, jat, ii + ish)];
                            pot.dvshdL[0][(ixyz, jat, ii + ish)] += factor * dqdL[(ixyz, jat, ii + ish)];
                        }
                    }
                }
            }
        } else {
            for iat in 0..structure.natoms {
                let izp = structure.elements[iat].atomic_number() as usize - 1;
                let q = wfn.qat[0][iat];
                let dqdr = &wfn.dqatdr[0];
                let dqdL = &wfn.dqatdL[0];

                let factor = 2.0 * q * self.hubbard_derivs[izp][0];
                for ixyz in 0..3 {
                    for jat in 0..structure.natoms {
                        pot.dvatdr[0][(ixyz, jat, iat)] += factor * dqdr[(ixyz, jat, iat)];
                        pot.dvatdL[0][(ixyz, jat, iat)] += factor * dqdL[(ixyz, jat, iat)];
                    }
                }
            }
        }
    }

    /// Get information about density dependent quantities used in the energy
    pub fn variable_info(&self) -> ScfInfo {
        if self.shell_resolved {
            ScfInfo::shell_resolved()
        } else {
            ScfInfo::atom_resolved()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mctc::io::Structure;
    use mctc::io::Element;
    use nalgebra::Point3;
    use crate::wavefunction::Wavefunction;
    use crate::basis::BasisSet;

    #[test]
    fn test_third_order_creation() {
        // Create a simple structure with 2 hydrogen atoms
        let elements = vec![
            Element::Hydrogen,
            Element::Hydrogen,
        ];
        let positions = vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(1.0, 0.0, 0.0),
        ];
        let structure = Structure::new(elements, positions).unwrap();

        // Test atom-resolved third-order interaction
        let hubbard_derivs = vec![
            vec![0.1], // H species
        ];
        let third_order = ThirdOrderInteraction::new(&structure, hubbard_derivs.clone(), None);
        assert!(!third_order.shell_resolved);
        assert!(third_order.nsh_at.is_empty());
        assert!(third_order.ish_at.is_empty());
        assert_eq!(third_order.hubbard_derivs[0][0], 0.1);

        // Test shell-resolved third-order interaction
        let hubbard_derivs = vec![
            vec![0.1, 0.2], // H species with 2 shells
        ];
        let third_order = ThirdOrderInteraction::new(&structure, hubbard_derivs, Some(&[2]));
        assert!(third_order.shell_resolved);
        assert_eq!(third_order.nsh_at, vec![2, 2]);
        assert_eq!(third_order.ish_at, vec![0, 2]);
        assert_eq!(third_order.hubbard_derivs[0][0], 0.1);
        assert_eq!(third_order.hubbard_derivs[0][1], 0.2);
    }

    #[test]
    fn test_third_order_energy() {
        let elements = vec![
            Element::Hydrogen,
        ];
        let positions = vec![
            Point3::new(0.0, 0.0, 0.0),
        ];
        let structure = Structure::new(elements, positions).unwrap();

        let hubbard_derivs = vec![
            vec![0.3],
        ];
        let third_order = ThirdOrderInteraction::new(&structure, hubbard_derivs, None);

        // Create a simple wavefunction
        let mut wfn = Wavefunction::new(&BasisSet::default(), &structure).unwrap();
        wfn.qat[0][0] = 1.0;

        let mut energies = vec![0.0];
        third_order.energy(&wfn, &structure, &mut energies);

        // Expected energy: 1^3 * 0.3 / 3 = 0.1
        assert!((energies[0] - 0.1).abs() < 1e-12);
    }
}
