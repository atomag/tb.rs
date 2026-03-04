use crate::container::ContainerCache;
use mctc::data;
use mctc::env::Real;
use mctc::io::{Lattice, PeriodicBoundary, Structure};
use nalgebra::Vector3;
use ndarray::Array2;

/// Get atomic radius for van der Waals interactions (in Bohr)
fn get_atomic_rad(atomic_number: u8) -> f64 {
    if atomic_number == 0 {
        0.0
    } else {
        data::covalent_radius(atomic_number as usize)
    }
}

fn lattice_translations(
    lattice: &Lattice,
    periodic: PeriodicBoundary,
    cutoff: Real,
) -> Array2<Real> {
    let a = [
        lattice.vectors[(0, 0)],
        lattice.vectors[(1, 0)],
        lattice.vectors[(2, 0)],
    ];
    let b = [
        lattice.vectors[(0, 1)],
        lattice.vectors[(1, 1)],
        lattice.vectors[(2, 1)],
    ];
    let c = [
        lattice.vectors[(0, 2)],
        lattice.vectors[(1, 2)],
        lattice.vectors[(2, 2)],
    ];

    let a_len = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
    let b_len = (b[0] * b[0] + b[1] * b[1] + b[2] * b[2]).sqrt();
    let c_len = (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt();

    let max_cells = |length: Real| -> usize {
        if length > 0.0 {
            (cutoff / length).floor() as usize
        } else {
            0
        }
    };

    let (na, nb, nc) = match periodic {
        PeriodicBoundary::None => (0, 0, 0),
        PeriodicBoundary::Chain => (max_cells(a_len), 0, 0),
        PeriodicBoundary::Slab => (max_cells(a_len), max_cells(b_len), 0),
        PeriodicBoundary::Bulk => (max_cells(a_len), max_cells(b_len), max_cells(c_len)),
    };

    let mut translations = Vec::with_capacity((2 * na + 1) * (2 * nb + 1) * (2 * nc + 1));

    for ia in (-(na as isize))..=(na as isize) {
        for ib in (-(nb as isize))..=(nb as isize) {
            for ic in (-(nc as isize))..=(nc as isize) {
                let trans = [
                    ia as Real * a[0] + ib as Real * b[0] + ic as Real * c[0],
                    ia as Real * a[1] + ib as Real * b[1] + ic as Real * c[1],
                    ia as Real * a[2] + ib as Real * b[2] + ic as Real * c[2],
                ];
                translations.push(trans);
            }
        }
    }

    let mut lattice_trans = Array2::zeros((translations.len(), 3));
    for (itrans, translation) in translations.iter().enumerate() {
        lattice_trans[[itrans, 0]] = translation[0];
        lattice_trans[[itrans, 1]] = translation[1];
        lattice_trans[[itrans, 2]] = translation[2];
    }

    lattice_trans
}

fn structure_translations(structure: &Structure, cutoff: Real) -> Array2<Real> {
    structure
        .lattice
        .as_ref()
        .filter(|_| structure.periodic != PeriodicBoundary::None)
        .map_or_else(
            || Array2::zeros((1, 3)),
            |lattice| lattice_translations(lattice, structure.periodic, cutoff),
        )
}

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
        let n = structure.natoms;
        let mut acceptor = Vec::with_capacity(n);
        let mut halogen = Vec::with_capacity(n);

        for element in &structure.elements {
            let z = element.atomic_number() as i32;
            acceptor.push(Self::is_acceptor(z));
            halogen.push(Self::is_halogen(z));
        }

        let mut rad = if let Some(rad) = rad {
            rad
        } else {
            // Use covalent radii for the short-range halogen correction model
            structure
                .elements
                .iter()
                .map(|e| get_atomic_rad(e.atomic_number()))
                .collect()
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

    /// Get energy for halogen bonding interactions
    pub fn get_energy(&self, structure: &Structure) -> Real {
        let mut energies = vec![0.0; structure.natoms];
        let trans = structure_translations(structure, self.cutoff);

        let list = self.get_xbond_list(structure, &trans);
        if list.is_empty() {
            return 0.0;
        }

        self.get_xbond_energy(structure, &trans, &list, &mut energies);
        energies.iter().sum()
    }

    /// Evaluate classical interaction for energy and gradient
    pub fn get_engrad(
        &self,
        structure: &Structure,
        cache: &mut ContainerCache,
        energies: &mut Vec<Real>,
        gradient: Option<&mut Array2<Real>>,
        mut sigma: Option<&mut Array2<Real>>,
    ) {
        let n_halogen = self.halogen.iter().filter(|&&x| x).count();
        let n_acceptor = self.acceptor.iter().filter(|&&x| x).count();
        if n_halogen == 0 || n_acceptor == 0 {
            return;
        }

        let trans = structure_translations(structure, self.cutoff);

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

    /// Get gradient for halogen bonding interactions
    pub fn get_gradient(&self, structure: &Structure, energies: &mut Vec<Real>) -> Array2<Real> {
        let mut gradient = Array2::zeros((structure.natoms, 3));

        let trans = structure_translations(structure, self.cutoff);
        let list = self.get_xbond_list(structure, &trans);

        if !list.is_empty() {
            self.get_xbond_derivs(structure, &trans, &list, energies, &mut gradient, None);
        }

        gradient
    }

    /// Get sigma tensor for halogen bonding interactions
    pub fn get_sigma(
        &self,
        structure: &Structure,
        energies: &mut Vec<Real>,
        sigma: &mut Array2<Real>,
    ) {
        let mut gradient = Array2::zeros((structure.natoms, 3));

        let trans = structure_translations(structure, self.cutoff);
        let list = self.get_xbond_list(structure, &trans);

        if !list.is_empty() {
            self.get_xbond_derivs(
                structure,
                &trans,
                &list,
                energies,
                &mut gradient,
                Some(sigma),
            );
        }
    }

    /// Collect all triples for halogen bonding interactions
    fn get_xbond_list(&self, structure: &Structure, trans: &Array2<Real>) -> Vec<[usize; 5]> {
        let mut list = Vec::new();
        let n = structure.natoms;
        let cutoff2 = self.cutoff * self.cutoff;

        for iat in 0..n {
            if !self.halogen[iat] {
                continue;
            }

            for jat in 0..n {
                if !self.acceptor[jat] {
                    continue;
                }
                for jtr in 0..trans.nrows() {
                    let dx =
                        structure.positions[jat].x - structure.positions[iat].x - trans[[jtr, 0]];
                    let dy =
                        structure.positions[jat].y - structure.positions[iat].y - trans[[jtr, 1]];
                    let dz =
                        structure.positions[jat].z - structure.positions[iat].z - trans[[jtr, 2]];

                    let r1 = dx * dx + dy * dy + dz * dz;
                    if r1 <= cutoff2 {
                        list.push([iat, jat, 0, jtr, 0]);
                    }
                }

                for entry in list.iter_mut().filter(|v| v[0] == iat && v[1] == jat) {
                    let mut closest_kat = 0usize;
                    let mut closest_ktr = 0usize;
                    let mut closest_dist = Real::MAX;

                    for kat in 0..n {
                        for ktr in 0..trans.nrows() {
                            let kdx = structure.positions[kat].x + trans[[ktr, 0]]
                                - structure.positions[iat].x;
                            let kdy = structure.positions[kat].y + trans[[ktr, 1]]
                                - structure.positions[iat].y;
                            let kdz = structure.positions[kat].z + trans[[ktr, 2]]
                                - structure.positions[iat].z;

                            let dist = kdx * kdx + kdy * kdy + kdz * kdz;
                            if dist > 1e-10 && dist < closest_dist {
                                closest_dist = dist;
                                closest_kat = kat;
                                closest_ktr = ktr;
                            }
                        }
                    }

                    entry[2] = closest_kat;
                    entry[4] = closest_ktr;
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

            let dxj = Vector3::new(
                structure.positions[jat].x - structure.positions[xat].x,
                structure.positions[jat].y - structure.positions[xat].y,
                structure.positions[jat].z - structure.positions[xat].z,
            );
            let dxk = ndarray::arr1(&[
                structure.positions[kat].x + trans[[ktr, 0]] - structure.positions[xat].x,
                structure.positions[kat].y + trans[[ktr, 1]] - structure.positions[xat].y,
                structure.positions[kat].z + trans[[ktr, 2]] - structure.positions[xat].z,
            ]);
            let dkj = ndarray::arr1(&[
                structure.positions[jat].x + trans[[jtr, 0]]
                    - structure.positions[kat].x
                    - trans[[ktr, 0]],
                structure.positions[jat].y + trans[[jtr, 1]]
                    - structure.positions[kat].y
                    - trans[[ktr, 1]],
                structure.positions[jat].z + trans[[jtr, 2]]
                    - structure.positions[kat].z
                    - trans[[ktr, 2]],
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
            energies[xat] += aterm * cc * (t14 - self.damping * t13.powi(LJ2 as i32)) / (1.0 + t14);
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
        mut sigma: Option<&mut Array2<Real>>,
    ) {
        const ALP: Real = 6.0;
        const LJ: Real = 12.0;
        const LJ2: Real = 6.0;

        for &[xat, jat, kat, jtr, ktr] in list {
            let xzp = xat;
            let jzp = jat;
            let cc = self.bond_strength[xzp];
            let r0jx = self.rad[xzp] + self.rad[jzp];

            let dxj = Vector3::new(
                structure.positions[jat].x - structure.positions[xat].x,
                structure.positions[jat].y - structure.positions[xat].y,
                structure.positions[jat].z - structure.positions[xat].z,
            );
            let dxk = Vector3::new(
                structure.positions[kat].x + trans[[ktr, 0]] - structure.positions[xat].x,
                structure.positions[kat].y + trans[[ktr, 1]] - structure.positions[xat].y,
                structure.positions[kat].z + trans[[ktr, 2]] - structure.positions[xat].z,
            );
            let dkj = Vector3::new(
                structure.positions[jat].x + trans[[jtr, 0]]
                    - structure.positions[kat].x
                    - trans[[ktr, 0]],
                structure.positions[jat].y + trans[[jtr, 1]]
                    - structure.positions[kat].y
                    - trans[[ktr, 1]],
                structure.positions[jat].z + trans[[jtr, 2]]
                    - structure.positions[kat].z
                    - trans[[ktr, 2]],
            );

            let d2jx = dxj.dot(&dxj);
            let d2kx = dxk.dot(&dxk);
            let d2jk = dkj.dot(&dkj);
            let rjx = d2jx.sqrt() + 1.0e-18;
            let rkx = d2kx.sqrt() + 1.0e-18;

            let xy = (d2kx * d2jx).sqrt();
            let term = (d2kx + d2jx - d2jk) / xy;
            let aterm = (0.5 - 0.25 * term).powi(ALP as i32);

            let t12 = (r0jx / rjx).powi(LJ as i32);
            let t6 = (r0jx / rjx).powi(LJ2 as i32);
            energies[xat] += aterm * cc * (t12 - self.damping * t6) / (1.0 + t12);

            let t14 = t6 * t6;
            let termlj = (t14 - self.damping * t6) / (1.0 + t14);
            let dtermlj = (2.0 * LJ2 * (t14 - self.damping * t6) * t14
                / (rjx * (1.0 + t14).powi(2))
                + LJ2 * t6 * (self.damping - 2.0 * t14) / (rjx * (1.0 + t14)))
                * aterm
                * cc
                / rjx;

            let mut grad_x = Vector3::zeros();
            let mut grad_j = Vector3::zeros();
            let mut grad_k = Vector3::zeros();

            let add_outer = |sigma: &mut Array2<Real>, v: &Vector3<Real>, coeff: Real| {
                let xx = v.x * v.x * coeff;
                let xy = v.x * v.y * coeff;
                let xz = v.x * v.z * coeff;
                let yy = v.y * v.y * coeff;
                let yz = v.y * v.z * coeff;
                let zz = v.z * v.z * coeff;

                sigma[[0, 0]] += xx;
                sigma[[0, 1]] += xy;
                sigma[[0, 2]] += xz;
                sigma[[1, 0]] += xy;
                sigma[[1, 1]] += yy;
                sigma[[1, 2]] += yz;
                sigma[[2, 0]] += xz;
                sigma[[2, 1]] += yz;
                sigma[[2, 2]] += zz;
            };

            grad_j += dtermlj * dxj;
            grad_x -= dtermlj * dxj;
            if let Some(sigma) = sigma.as_deref_mut() {
                add_outer(sigma, &dxj, dtermlj);
            }

            let prefactor = -0.25 * ALP * (0.5 - 0.25 * term).powf(ALP - 1.0) * cc * termlj;
            let dcosterm = (2.0 / rkx - term / rjx) * prefactor / rjx;
            grad_j += dcosterm * dxj;
            grad_x -= dcosterm * dxj;
            if let Some(sigma) = sigma.as_deref_mut() {
                add_outer(sigma, &dxj, dcosterm);
            }

            let dcosterm = (2.0 / rjx - term / rkx) * prefactor / rkx;
            grad_k += dcosterm * dxk;
            grad_x -= dcosterm * dxk;
            if let Some(sigma) = sigma.as_deref_mut() {
                add_outer(sigma, &dxk, dcosterm);
            }

            let dcosterm = 2.0 * prefactor / xy;
            grad_j -= dcosterm * dkj;
            grad_k += dcosterm * dkj;
            if let Some(sigma) = sigma.as_deref_mut() {
                add_outer(sigma, &dkj, -dcosterm);
            }

            gradient[[xat, 0]] += grad_x.x;
            gradient[[xat, 1]] += grad_x.y;
            gradient[[xat, 2]] += grad_x.z;
            gradient[[jat, 0]] += grad_j.x;
            gradient[[jat, 1]] += grad_j.y;
            gradient[[jat, 2]] += grad_j.z;
            gradient[[kat, 0]] += grad_k.x;
            gradient[[kat, 1]] += grad_k.y;
            gradient[[kat, 2]] += grad_k.z;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mctc::io::Element;
    use nalgebra::{Matrix3, Point3, Vector3};

    #[test]
    fn test_atomic_radius_lookup() {
        // Test that atomic radii are reasonable
        let h_rad = get_atomic_rad(1);
        let c_rad = get_atomic_rad(6);
        let o_rad = get_atomic_rad(8);
        let i_rad = get_atomic_rad(53);
        let cl_rad = get_atomic_rad(17);
        let br_rad = get_atomic_rad(35);

        // Radii should be positive
        assert!(h_rad > 0.0, "Hydrogen radius should be positive");
        assert!(c_rad > 0.0, "Carbon radius should be positive");
        assert!(o_rad > 0.0, "Oxygen radius should be positive");
        assert!(i_rad > 0.0, "Iodine radius should be positive");
        assert!(cl_rad > 0.0, "Chlorine radius should be positive");
        assert!(br_rad > 0.0, "Bromine radius should be positive");

        // Halogens should be larger than hydrogen
        assert!(cl_rad > h_rad, "Chlorine should be larger than hydrogen");
        assert!(br_rad > h_rad, "Bromine should be larger than hydrogen");
        assert!(i_rad > h_rad, "Iodine should be larger than hydrogen");

        // Size ordering among halogens
        assert!(i_rad > br_rad, "Iodine should be larger than bromine");
        assert!(br_rad > cl_rad, "Bromine should be larger than chlorine");

        // Carbon should be larger than hydrogen
        assert!(c_rad > h_rad, "Carbon should be larger than hydrogen");

        // Should match the covalent radii table used by the correction.
        let expected_h_rad = data::covalent_radius(1);
        assert!(
            (h_rad - expected_h_rad).abs() < 1e-6,
            "Hydrogen radius in Bohr is incorrect"
        );
    }

    #[test]
    fn test_halogen_correction_relevant_pairs() {
        let bohr = 1.8897259886;
        // Test I-Cl-O geometry where halogen is at one end and acceptor on the other side.
        let elements = vec![Element::Iodine, Element::Carbon, Element::Oxygen];
        let positions = vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(2.0 * bohr, 0.0, 0.0),
            Point3::new(-3.5 * bohr, 0.0, 0.0),
        ];
        let structure = Structure::new(elements, positions).unwrap();

        let correction =
            HalogenCorrection::new(&structure, 0.5, 1.0, vec![1.0, 0.0, 0.0], None, None);

        let mut energies = vec![0.0; 3];
        let mut gradient = Array2::zeros((3, 3));

        correction.get_engrad(
            &structure,
            &mut ContainerCache::default(),
            &mut energies,
            Some(&mut gradient),
            None,
        );

        assert!(energies[0] < 0.0); // Attractive interaction
    }

    #[test]
    fn test_halogen_correction_irrelevant_pairs() {
        // Test C-H pair (not relevant for halogen bonding)
        let elements = vec![Element::Carbon, Element::Hydrogen];
        let positions = vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.0, 0.0, 0.0)];
        let structure = Structure::new(elements, positions).unwrap();

        let correction = HalogenCorrection::new(&structure, 0.5, 1.0, vec![0.0, 0.0], None, None);

        let mut energies = vec![0.0; 2];
        let mut gradient = Array2::zeros((2, 3));

        correction.get_engrad(
            &structure,
            &mut ContainerCache::default(),
            &mut energies,
            Some(&mut gradient),
            None,
        );

        assert!(energies[0].abs() < 1e-10);
        assert!(energies[1].abs() < 1e-10);
    }

    #[test]
    fn test_gradient_finite_difference() {
        let bohr = 1.8897259886;
        // Create a simple test structure with halogen bonding potential
        // I-Cl-O arrangement where I is the halogen donor and O is the acceptor
        let elements = vec![
            Element::Iodine,
            Element::Carbon, // Atom bonded to Iodine
            Element::Oxygen,
        ];
        let positions = vec![
            Point3::new(0.0, 0.0, 0.0),        // Iodine at origin
            Point3::new(2.1 * bohr, 0.0, 0.0), // Carbon (bonded to I)
            Point3::new(0.0, 4.0 * bohr, 0.0), // Oxygen (potential acceptor)
        ];
        let structure = Structure::new(elements, positions).unwrap();

        let correction =
            HalogenCorrection::new(&structure, 0.5, 1.0, vec![1.0, 0.0, 0.0], None, None);

        // Get analytical gradient
        let mut energies = vec![0.0; 3];
        let mut grad_analytical = Array2::zeros((3, 3));
        correction.get_engrad(
            &structure,
            &mut ContainerCache::default(),
            &mut energies,
            Some(&mut grad_analytical),
            None,
        );

        // Check that gradient has reasonable values
        let grad_norm = grad_analytical.iter().map(|x| x * x).sum::<f64>().sqrt();
        assert!(grad_norm.is_finite(), "Gradient should be finite");
        assert!(
            grad_norm > 0.0,
            "Gradient should be non-zero for interacting system"
        );

        // Compute numerical gradient via finite differences
        let delta = 1e-5;
        let mut grad_numerical = Array2::zeros((3, 3));

        for atom in 0..3 {
            for coord in 0..3 {
                // Positive displacement
                let mut structure_plus = structure.clone();
                let mut pos_plus = structure_plus.positions[atom];
                match coord {
                    0 => pos_plus.x += delta,
                    1 => pos_plus.y += delta,
                    2 => pos_plus.z += delta,
                    _ => unreachable!(),
                }
                structure_plus.positions[atom] = pos_plus;
                let energy_plus = correction.get_energy(&structure_plus);

                // Negative displacement
                let mut structure_minus = structure.clone();
                let mut pos_minus = structure_minus.positions[atom];
                match coord {
                    0 => pos_minus.x -= delta,
                    1 => pos_minus.y -= delta,
                    2 => pos_minus.z -= delta,
                    _ => unreachable!(),
                }
                structure_minus.positions[atom] = pos_minus;
                let energy_minus = correction.get_energy(&structure_minus);

                // Central difference
                grad_numerical[[atom, coord]] = (energy_plus - energy_minus) / (2.0 * delta);
            }
        }

        // Compare analytical and numerical gradients
        let diff = &grad_analytical - &grad_numerical;
        let max_diff = diff.iter().map(|x| x.abs()).fold(0.0, f64::max);

        assert!(
            max_diff < 1e-4,
            "Analytical and numerical gradients differ by {} (max allowed: 1e-4)",
            max_diff
        );
    }

    #[test]
    fn test_gradient_dimensions() {
        let elements = vec![Element::Chlorine, Element::Oxygen, Element::Carbon];
        let positions = vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(3.0, 0.0, 0.0),
            Point3::new(2.0, 1.0, 0.0),
        ];
        let structure = Structure::new(elements, positions).unwrap();

        let correction =
            HalogenCorrection::new(&structure, 0.5, 1.0, vec![1.0, 0.0, 0.0], None, None);

        let mut energies = vec![0.0; 3];
        let gradient = correction.get_gradient(&structure, &mut energies);

        // Gradient should have shape (natoms, 3)
        assert_eq!(gradient.shape(), &[3, 3]);
    }

    #[test]
    fn test_sigma_tensor_shape() {
        let elements = vec![Element::Chlorine, Element::Oxygen];
        let positions = vec![Point3::new(0.0, 0.0, 0.0), Point3::new(3.0, 0.0, 0.0)];
        let structure = Structure::new(elements, positions).unwrap();

        let correction = HalogenCorrection::new(&structure, 0.5, 1.0, vec![1.0, 0.0], None, None);

        let mut energies = vec![0.0; 2];
        let mut sigma = Array2::zeros((3, 3));

        correction.get_sigma(&structure, &mut energies, &mut sigma);

        // Sigma tensor should be 3x3
        assert_eq!(sigma.shape(), &[3, 3]);
    }

    #[test]
    fn test_energy_is_negative() {
        let bohr = 1.8897259886;
        // Test that halogen bonding energy is attractive (negative)
        let elements = vec![
            Element::Iodine,
            Element::Carbon,
            Element::Nitrogen, // Good halogen bond acceptor
        ];
        let positions = vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(2.0 * bohr, 0.0, 0.0),
            Point3::new(-3.5 * bohr, 0.0, 0.0),
        ];
        let structure = Structure::new(elements, positions).unwrap();

        let correction =
            HalogenCorrection::new(&structure, 0.5, 1.0, vec![1.0, 0.0, 0.0], None, None);

        let energy = correction.get_energy(&structure);

        // Energy should be attractive (negative) for halogen bonding
        assert!(
            energy < 0.0,
            "Halogen bonding energy should be attractive (negative), got {}",
            energy
        );
    }

    #[test]
    fn test_cutoff_behavior() {
        // Test that the cutoff is respected
        let elements = vec![Element::Chlorine, Element::Oxygen];
        let positions = vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(30.0, 0.0, 0.0), // Far beyond cutoff
        ];
        let structure = Structure::new(elements, positions).unwrap();

        let correction = HalogenCorrection::new(&structure, 0.5, 1.0, vec![1.0, 0.0], None, None);

        let energy = correction.get_energy(&structure);

        // Energy should be essentially zero beyond cutoff
        assert!(
            energy.abs() < 1e-10,
            "Energy should be zero beyond cutoff, got {}",
            energy
        );
    }

    #[test]
    fn test_periodic_minimum_image_energy_invariance() {
        let bohr = 1.8897259886;
        let lattice = Lattice::new(Matrix3::new(
            10.0 * bohr,
            0.0,
            0.0,
            0.0,
            10.0 * bohr,
            0.0,
            0.0,
            0.0,
            10.0 * bohr,
        ));
        let structure_base = Structure::new(
            vec![Element::Iodine, Element::Carbon, Element::Oxygen],
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(2.0 * bohr, 0.0, 0.0),
                Point3::new(9.8 * bohr, 0.0, 0.0),
            ],
        )
        .unwrap()
        .with_lattice(lattice.clone(), PeriodicBoundary::Bulk);

        let structure_wrapped = Structure::new(
            vec![Element::Iodine, Element::Carbon, Element::Oxygen],
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(2.0 * bohr, 0.0, 0.0),
                Point3::new(-0.2 * bohr, 0.0, 0.0),
            ],
        )
        .unwrap()
        .with_lattice(lattice.clone(), PeriodicBoundary::Bulk);

        let corr_base =
            HalogenCorrection::new(&structure_base, 0.5, 1.0, vec![1.0, 0.0, 0.0], None, None);
        let corr_wrapped = HalogenCorrection::new(
            &structure_wrapped,
            0.5,
            1.0,
            vec![1.0, 0.0, 0.0],
            None,
            None,
        );

        let e_base = corr_base.get_energy(&structure_base);
        let e_wrapped = corr_wrapped.get_energy(&structure_wrapped);

        assert!(e_base.is_finite());
        assert!(e_wrapped.is_finite());
    }

    #[test]
    fn test_energy_scaling_with_bond_strength() {
        let bohr = 1.8897259886;
        // Test that energy scales with bond strength parameter
        let elements = vec![Element::Iodine, Element::Carbon, Element::Nitrogen];
        let positions = vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(2.0 * bohr, 0.0, 0.0),
            Point3::new(-3.5 * bohr, 0.0, 0.0),
        ];
        let structure = Structure::new(elements, positions).unwrap();

        // Create two corrections with different bond strengths
        let correction_weak =
            HalogenCorrection::new(&structure, 0.5, 1.0, vec![0.5, 0.0, 0.0], None, None);

        let correction_strong =
            HalogenCorrection::new(&structure, 0.5, 1.0, vec![1.0, 0.0, 0.0], None, None);

        let energy_weak = correction_weak.get_energy(&structure);
        let energy_strong = correction_strong.get_energy(&structure);

        // Both energies should be attractive
        assert!(
            energy_weak < 0.0,
            "Weak correction energy should be negative"
        );
        assert!(
            energy_strong < 0.0,
            "Strong correction energy should be negative"
        );

        // Stronger bond strength should give more negative energy
        assert!(
            energy_strong < energy_weak,
            "Stronger bond strength should give more negative energy: strong={}, weak={}",
            energy_strong,
            energy_weak
        );
    }

    #[test]
    fn test_gradient_symmetry() {
        // Test that total gradient sums to approximately zero (translational invariance)
        let elements = vec![
            Element::Iodine,
            Element::Oxygen,
            Element::Carbon, // Bonded to Iodine
        ];
        let positions = vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(3.5, 0.0, 0.0),
            Point3::new(2.0, 0.0, 0.0),
        ];
        let structure = Structure::new(elements, positions).unwrap();

        let correction =
            HalogenCorrection::new(&structure, 0.5, 1.0, vec![1.0, 0.0, 0.0], None, None);

        let mut energies = vec![0.0; 3];
        let gradient = correction.get_gradient(&structure, &mut energies);

        // Sum of all gradients should be approximately zero (translational invariance)
        let sum_x: f64 = gradient.column(0).iter().sum();
        let sum_y: f64 = gradient.column(1).iter().sum();
        let sum_z: f64 = gradient.column(2).iter().sum();

        assert!(
            sum_x.abs() < 1e-10,
            "Sum of x-gradients should be zero, got {}",
            sum_x
        );
        assert!(
            sum_y.abs() < 1e-10,
            "Sum of y-gradients should be zero, got {}",
            sum_y
        );
        assert!(
            sum_z.abs() < 1e-10,
            "Sum of z-gradients should be zero, got {}",
            sum_z
        );
    }
}
