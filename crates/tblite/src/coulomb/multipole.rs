use nalgebra::{Point3, Vector3};

/// Multipole-multipole Coulomb interactions
pub struct MultipoleCoulomb {
    /// Damping parameter
    pub damp: f64,
    /// Multipole expansion level (dipole, quadrupole)
    pub max_order: usize,
}

impl MultipoleCoulomb {
    /// Create for GFN2
    pub fn from_gfn2() -> Self {
        Self {
            damp: 2.0,
            max_order: 2,  // Include quadrupole
        }
    }

    /// Compute charge-dipole interaction energy
    pub fn charge_dipole_energy(
        &self,
        q1: f64,
        r1: &Point3<f64>,
        dip2: &Vector3<f64>,
        r2: &Point3<f64>,
    ) -> f64 {
        let r_vec = r2 - r1;
        let r = r_vec.norm();

        // Charge-dipole: q * (dip · r) / r^3
        let interaction = q1 * dip2.dot(&r_vec) / (r * r * r);

        // Apply damping
        interaction * libm::erf(self.damp * r)
    }

    /// Compute dipole-dipole interaction energy
    pub fn dipole_dipole_energy(
        &self,
        dip1: &Vector3<f64>,
        r1: &Point3<f64>,
        dip2: &Vector3<f64>,
        r2: &Point3<f64>,
    ) -> f64 {
        let r_vec = r2 - r1;
        let r = r_vec.norm();
        let r_hat = r_vec / r;

        // Dipole-dipole: (dip1 · dip2) - 3*(dip1 · r_hat)*(dip2 · r_hat)
        let dot_product = dip1.dot(dip2);
        let projection1 = dip1.dot(&r_hat);
        let projection2 = dip2.dot(&r_hat);

        let interaction = (dot_product - 3.0 * projection1 * projection2) / (r * r * r);

        // Apply damping
        interaction * libm::erf(self.damp * r)
    }

    /// Compute total multipole energy for a set of atoms
    pub fn total_multipole_energy(
        &self,
        charges: &[f64],
        dipoles: &[Vector3<f64>],
        positions: &[Point3<f64>],
    ) -> f64 {
        let mut energy = 0.0;

        for i in 0..charges.len() {
            for j in (i+1)..charges.len() {
                // Charge-charge
                let r_vec = positions[j] - positions[i];
                let r = r_vec.norm();
                let gamma = libm::erf(self.damp * r) / r;
                energy += charges[i] * charges[j] * gamma;

                // Charge-dipole
                if self.max_order >= 1 {
                    energy += self.charge_dipole_energy(
                        charges[i], &positions[i],
                        &dipoles[j], &positions[j]
                    );
                    energy += self.charge_dipole_energy(
                        charges[j], &positions[j],
                        &dipoles[i], &positions[i]
                    );
                }

                // Dipole-dipole
                if self.max_order >= 1 {
                    energy += self.dipole_dipole_energy(
                        &dipoles[i], &positions[i],
                        &dipoles[j], &positions[j]
                    );
                }
            }
        }

        energy
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::{Point3, Vector3};

    #[test]
    fn test_charge_dipole_energy() {
        let coulomb = MultipoleCoulomb::from_gfn2();
        let q1 = 1.0;
        let r1 = Point3::new(0.0, 0.0, 0.0);
        let dip2 = Vector3::new(1.0, 0.0, 0.0);
        let r2 = Point3::new(1.0, 0.0, 0.0);

        let energy = coulomb.charge_dipole_energy(q1, &r1, &dip2, &r2);

        assert!(energy.abs() < 1.0); // Sanity check
    }

    #[test]
    fn test_dipole_dipole_energy() {
        let coulomb = MultipoleCoulomb::from_gfn2();
        let dip1 = Vector3::new(1.0, 0.0, 0.0);
        let r1 = Point3::new(0.0, 0.0, 0.0);
        let dip2 = Vector3::new(1.0, 0.0, 0.0);
        let r2 = Point3::new(1.0, 0.0, 0.0);

        let energy = coulomb.dipole_dipole_energy(&dip1, &r1, &dip2, &r2);

        assert!(energy.abs() < 1.0); // Sanity check
    }

    #[test]
    fn test_multipole_at_large_distance() {
        let coulomb = MultipoleCoulomb::from_gfn2();
        let charges = vec![1.0, -1.0];
        let dipoles = vec![
            Vector3::new(0.1, 0.0, 0.0),
            Vector3::new(-0.1, 0.0, 0.0),
        ];
        let positions = vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(10.0, 0.0, 0.0), // Large distance
        ];

        let total_energy = coulomb.total_multipole_energy(&charges, &dipoles, &positions);

        // At large distances, erf(w*r) ≈ 1, so charge-charge dominates
        let charge_charge_energy = charges[0] * charges[1] / 10.0;

        assert!((total_energy - charge_charge_energy).abs() < 1e-2);
    }
}
