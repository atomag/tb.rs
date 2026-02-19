use mctc::io::Structure;
use mctc::env::Real;
use ndarray::Array2;
use ndarray::Array3;
use crate::container::ContainerCache;

/// Classical halogen bonding correction
#[derive(Debug, Clone)]
pub struct HalogenCorrection {
    /// Interaction strength of the halogen bond
    bond_strength: Vec<Real>,
    /// Atomic radii of all atoms
    rad: Vec<Real>,
    /// Damping for the interaction potential
    damping: Real,
    /// Suitable acceptors for halogen bonding interactions
    acceptor: Vec<bool>,
    /// Suitable donors for halogen bonding interactions
    halogen: Vec<bool>,
    /// Real-space cutoff
    cutoff: Real,
}

impl HalogenCorrection {
    /// Create a new halogen bonding correction
    pub fn new(
        structure: &Structure,
        damping: Real,
        rad_scale: Real,
        bond_strength: Vec<Real>,
        rad: Option<Vec<Real>>,
        cutoff: Option<Real>,
    ) -> Self {
        let n = structure.atoms.len();
        let mut acceptor = Vec::with_capacity(n);
        let mut halogen = Vec::with_capacity(n);

        for &z in &structure.numbers {
            acceptor.push(Self::is_acceptor(z));
            halogen.push(Self::is_halogen(z));
        }

        let mut rad = if let Some(rad) = rad {
            rad
        } else {
            // TODO: Replace with get_atomic_rad implementation once available
            vec![1.0; n] // Temporary placeholder
        };

        for r in &mut rad {
            *r *= rad_scale;
        }

        Self {
            bond_strength,
            rad,
            damping,
            acceptor,
            halogen,
            cutoff: cutoff.unwrap_or(20.0),
        }
    }

    /// Check whether an atom qualifies as halogen bond donor
    fn is_halogen(num: i32) -> bool {
        matches!(num, 17 | 35 | 53 | 85) // Cl, Br, I, At
    }

    /// Check whether an atom qualifies as halogen bond acceptor
    fn is_acceptor(num: i32) -> bool {
        matches!(num, 7 | 8 | 15 | 16) // N, O, P, S
    }

    /// Evaluate classical interaction for energy and gradient
    pub fn get_engrad(
        &self,
        structure: &Structure,
        cache: &mut ContainerCache,
        energies: &mut Vec<Real>,
        gradient: Option<&mut Array2<Real>>,
        sigma: Option<&mut Array2<Real>>,
    ) {
        let n_halogen = self.halogen.iter().filter(|&&x| x).count();
        let n_acceptor = self.acceptor.iter().filter(|&&x| x).count();
        if n_halogen == 0 || n_acceptor == 0 {
            return;
        }

        // TODO: Implement periodic cutoff handling (get_lattice_points)
        let trans = ndarray::arr2(&[[0.0, 0.0, 0.0]]); // No periodic boundary conditions

        let list = self.get_xbond_list(structure, &trans);
        if list.is_empty() {
            return;
        }

        if let Some(gradient) = gradient {
            self.get_xbond_derivs(structure, &trans, &list, energies, gradient, sigma);
        } else {
            self.get_xbond_energy(structure, &trans, &list, energies);
        }
    }

    /// Collect all triples for halogen bonding interactions
    fn get_xbond_list(&self, structure: &Structure, trans: &Array2<Real>) -> Vec<[usize; 5]> {
        let mut list = Vec::new();
        let n = structure.atoms.len();

        for iat in 0..n {
            if !self.halogen[iat] {
                continue;
            }

            for jat in 0..n {
                if !self.acceptor[jat] {
                    continue;
                }

                for jtr in 0..trans.ncols() {
                    let dx = structure.atoms.positions[[jat, 0]] - structure.atoms.positions[[iat, 0]]
                        - trans[[0, jtr]];
                    let dy = structure.atoms.positions[[jat, 1]] - structure.atoms.positions[[iat, 1]]
                        - trans[[1, jtr]];
                    let dz = structure.atoms.positions[[jat, 2]] - structure.atoms.positions[[iat, 2]]
                        - trans[[2, jtr]];

                    let r1 = (dx * dx + dy * dy + dz * dz).sqrt();
                    if r1 > self.cutoff {
                        continue;
                    }

                    let mut closest_kat = 0;
                    let mut closest_dist = Real::MAX;

                    for kat in 0..n {
                        for ktr in 0..trans.ncols() {
                            let kdx = structure.atoms.positions[[kat, 0]] + trans[[0, ktr]]
                                - structure.atoms.positions[[iat, 0]];
                            let kdy = structure.atoms.positions[[kat, 1]] + trans[[1, ktr]]
                                - structure.atoms.positions[[iat, 1]];
                            let kdz = structure.atoms.positions[[kat, 2]] + trans[[2, ktr]]
                                - structure.atoms.positions[[iat, 2]];

                            let dist = (kdx * kdx + kdy * kdy + kdz * kdz).sqrt();
                            if dist < closest_dist && dist > 1e-10 {
                                closest_dist = dist;
                                closest_kat = kat;
                            }
                        }
                    }

                    list.push([iat, jat, closest_kat, jtr, 0]); // Assuming ktr=0 for now
                }
            }
        }

        list
    }

    /// Get energy contributions from halogen bonding interactions
    fn get_xbond_energy(
        &self,
        structure: &Structure,
        trans: &Array2<Real>,
        list: &[[usize; 5]],
        energies: &mut Vec<Real>,
    ) {
        const ALP: Real = 6.0;
        const LJ: Real = 12.0;
        const LJ2: Real = 6.0;

        for &[xat, jat, kat, jtr, ktr] in list {
            let xzp = xat;
            let jzp = jat;
            let cc = self.bond_strength[xzp];
            let r0jx = self.rad[xzp] + self.rad[jzp];

            let dxj = ndarray::arr1(&[
                structure.atoms.positions[[jat, 0]] - structure.atoms.positions[[xat, 0]],
                structure.atoms.positions[[jat, 1]] - structure.atoms.positions[[xat, 1]],
                structure.atoms.positions[[jat, 2]] - structure.atoms.positions[[xat, 2]],
            ]);
            let dxk = ndarray::arr1(&[
                structure.atoms.positions[[kat, 0]] + trans[[0, ktr]]
                    - structure.atoms.positions[[xat, 0]],
                structure.atoms.positions[[kat, 1]] + trans[[1, ktr]]
                    - structure.atoms.positions[[xat, 1]],
                structure.atoms.positions[[kat, 2]] + trans[[2, ktr]]
                    - structure.atoms.positions[[xat, 2]],
            ]);
            let dkj = ndarray::arr1(&[
                structure.atoms.positions[[jat, 0]] + trans[[0, jtr]]
                    - structure.atoms.positions[[kat, 0]]
                    - trans[[0, ktr]],
                structure.atoms.positions[[jat, 1]] + trans[[1, jtr]]
                    - structure.atoms.positions[[kat, 1]]
                    - trans[[1, ktr]],
                structure.atoms.positions[[jat, 2]] + trans[[2, jtr]]
                    - structure.atoms.positions[[kat, 2]]
                    - trans[[2, ktr]],
            ]);

            let d2jx = dxj.dot(&dxj);
            let d2kx = dxk.dot(&dxk);
            let d2jk = dkj.dot(&dkj);
            let rjx = d2jx.sqrt();

            // Angle term (cosine of kat-xat-jat)
            let xy = (d2kx * d2jx).sqrt();
            let term = (d2kx + d2jx - d2jk) / xy;
            let aterm = (0.5 - 0.25 * term).powi(ALP as i32);
            let t13 = r0jx / rjx;
            let t14 = t13.powi(LJ as i32);
            energies[xat] += aterm * cc * (t14 - self.damping * t13.powi(LJ2 as i32))
                / (1.0 + t14);
        }
    }

    /// Get energy and its derivatives for halogen bonding interactions
    fn get_xbond_derivs(
        &self,
        structure: &Structure,
        trans: &Array2<Real>,
        list: &[[usize; 5]],
        energies: &mut Vec<Real>,
        gradient: &mut Array2<Real>,
        sigma: Option<&mut Array2<Real>>,
    ) {
        const ALP: Real = 6.0;
        const LJ: Real = 12.0;
        const LJ2: Real = 6.0;

        for &[xat, jat, kat, jtr, ktr] in list {
            let xzp = xat;
            let jzp = jat;
            let cc = self.bond_strength[xzp];
            let r0jx = self.rad[xzp] + self.rad[jzp];

            let dxj = ndarray::arr1(&[
                structure.atoms.positions[[jat, 0]] - structure.atoms.positions[[xat, 0]],
                structure.atoms.positions[[jat, 1]] - structure.atoms.positions[[xat, 1]],
                structure.atoms.positions[[jat, 2]] - structure.atoms.positions[[xat, 2]],
            ]);
            let dxk = ndarray::arr1(&[
                structure.atoms.positions[[kat, 0]] + trans[[0, ktr]]
                    - structure.atoms.positions[[xat, 0]],
                structure.atoms.positions[[kat, 1]] + trans[[1, ktr]]
                    - structure.atoms.positions[[xat, 1]],
                structure.atoms.positions[[kat, 2]] + trans[[2, ktr]]
                    - structure.atoms.positions[[xat, 2]],
            ]);
            let dkj = ndarray::arr1(&[
                structure.atoms.positions[[jat, 0]] + trans[[0, jtr]]
                    - structure.atoms.positions[[kat, 0]]
                    - trans[[0, ktr]],
                structure.atoms.positions[[jat, 1]] + trans[[1, jtr]]
                    - structure.atoms.positions[[kat, 1]]
                    - trans[[1, ktr]],
                structure.atoms.positions[[jat, 2]] + trans[[2, jtr]]
                    - structure.atoms.positions[[kat, 2]]
                    - trans[[2, ktr]],
            ]);

            let d2jx = dxj.dot(&dxj);
            let d2kx = dxk.dot(&dxk);
            let d2jk = dkj.dot(&dkj);
            let rjx = d2jx.sqrt() + 1.0e-18;
            let rkx = d2kx.sqrt() + 1.0e-18;

            let xy = (d2kx * d2jx).sqrt();
            let term = (d2kx + d2jx - d2jk) / xy;
            let aterm = (0.5 - 0.25 * term).powi(ALP as i32);

            let t13 = r0jx / rjx;
            let t14 = t13.powi(LJ as i32);
            energies[xat] += aterm * cc * (t14 - self.damping * t13.powi(LJ2 as i32)) / (1.0 + t14);

            // TODO: Implement gradient and sigma calculations
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mctc::io::Atom;

    #[test]
    fn test_halogen_correction_relevant_pairs() {
        // Test Cl-O pair
        let mut structure = Structure::new(2, 0);
        structure.atoms.positions = ndarray::arr3(&[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]]);
        structure.numbers = vec![17, 8]; // Cl and O

        let correction = HalogenCorrection::new(
            &structure,
            0.5,
            1.0,
            vec![1.0, 0.0],
            None,
            None,
        );

        let mut energies = vec![0.0; 2];
        let mut gradient = Array2::zeros((2, 3));

        correction.get_engrad(&structure, &mut ContainerCache::default(), &mut energies, Some(&mut gradient), None);

        assert!(energies[0] < 0.0); // Attractive interaction
    }

    #[test]
    fn test_halogen_correction_irrelevant_pairs() {
        // Test C-H pair (not relevant for halogen bonding)
        let mut structure = Structure::new(2, 0);
        structure.atoms.positions = ndarray::arr3(&[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]);
        structure.numbers = vec![6, 1]; // C and H

        let correction = HalogenCorrection::new(
            &structure,
            0.5,
            1.0,
            vec![0.0, 0.0],
            None,
            None,
        );

        let mut energies = vec![0.0; 2];
        let mut gradient = Array2::zeros((2, 3));

        correction.get_engrad(&structure, &mut ContainerCache::default(), &mut energies, Some(&mut gradient), None);

        assert!(energies[0].abs() < 1e-10);
        assert!(energies[1].abs() < 1e-10);
    }
}
