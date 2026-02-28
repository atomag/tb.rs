use nalgebra::{Point3, Vector3};
use ndarray;
use anyhow::Result;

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
            max_order: 2, // Include quadrupole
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
        let r_vec = r1 - r2;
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
            for j in (i + 1)..charges.len() {
                // Charge-charge
                let r_vec = positions[j] - positions[i];
                let r = r_vec.norm();
                let gamma = libm::erf(self.damp * r) / r;
                energy += charges[i] * charges[j] * gamma;

                // Charge-dipole
                if self.max_order >= 1 {
                    energy += self.charge_dipole_energy(
                        charges[i],
                        &positions[i],
                        &dipoles[j],
                        &positions[j],
                    );
                    energy += self.charge_dipole_energy(
                        charges[j],
                        &positions[j],
                        &dipoles[i],
                        &positions[i],
                    );
                }

                // Dipole-dipole
                if self.max_order >= 1 {
                    energy += self.dipole_dipole_energy(
                        &dipoles[i],
                        &positions[i],
                        &dipoles[j],
                        &positions[j],
                    );
                }
            }
        }

        energy
    }

    /// Compute multipole-only energy terms (without charge-charge).
    pub fn multipole_correction_energy(
        &self,
        charges: &[f64],
        dipoles: &[Vector3<f64>],
        positions: &[Point3<f64>],
    ) -> f64 {
        let mut energy = 0.0;
        for i in 0..charges.len() {
            for j in (i + 1)..charges.len() {
                if self.max_order >= 1 {
                    energy += self.charge_dipole_energy(
                        charges[i],
                        &positions[i],
                        &dipoles[j],
                        &positions[j],
                    );
                    energy += self.charge_dipole_energy(
                        charges[j],
                        &positions[j],
                        &dipoles[i],
                        &positions[i],
                    );
                    energy += self.dipole_dipole_energy(
                        &dipoles[i],
                        &positions[i],
                        &dipoles[j],
                        &positions[j],
                    );
                }
            }
        }
        energy
    }

    /// Accumulate damped multipole-style atomic potential terms.
    ///
    /// This adds:
    /// - charge-dipole potential to `vat`
    /// - damped electric field to `vdp` (from charges and dipoles)
    /// - damped field-gradient terms to `vqp` (from charges)
    pub fn accumulate_potential(
        &self,
        charges: &[f64],
        dipoles: &[Vector3<f64>],
        positions: &[Point3<f64>],
        vat: &mut [f64],
        mut vdp: Option<&mut [[f64; 3]]>,
        mut vqp: Option<&mut [[f64; 6]]>,
    ) {
        let nat = charges
            .len()
            .min(dipoles.len())
            .min(positions.len())
            .min(vat.len());

        for i in 0..nat {
            for j in 0..nat {
                if i == j {
                    continue;
                }

                let r_vec = positions[i] - positions[j];
                let r = r_vec.norm();
                if r < 1e-12 {
                    continue;
                }

                let inv_r = 1.0 / r;
                let inv_r3 = inv_r * inv_r * inv_r;
                let damp = libm::erf(self.damp * r);

                // Charge-dipole contribution (damped).
                if self.max_order >= 1 {
                    vat[i] += damp * dipoles[j].dot(&r_vec) * inv_r3;
                }

                // Damped electric field from charge j at atom i.
                if let Some(vdp_ref) = vdp.as_deref_mut() {
                    if i < vdp_ref.len() {
                        let pref = -charges[j] * damp * inv_r3;
                        vdp_ref[i][0] += pref * r_vec[0];
                        vdp_ref[i][1] += pref * r_vec[1];
                        vdp_ref[i][2] += pref * r_vec[2];

                        if self.max_order >= 1 {
                            let mu = dipoles[j];
                            let mu_dot_r = mu.dot(&r_vec);
                            let inv_r5 = inv_r3 * inv_r * inv_r;
                            let dip_pref = damp * inv_r5;
                            vdp_ref[i][0] += dip_pref * (3.0 * r_vec[0] * mu_dot_r - mu[0] * r * r);
                            vdp_ref[i][1] += dip_pref * (3.0 * r_vec[1] * mu_dot_r - mu[1] * r * r);
                            vdp_ref[i][2] += dip_pref * (3.0 * r_vec[2] * mu_dot_r - mu[2] * r * r);
                        }
                    }
                }

                if let Some(vqp_ref) = vqp.as_deref_mut() {
                    if i < vqp_ref.len() {
                        let inv_r5 = inv_r3 * inv_r * inv_r;
                        let pref = charges[j] * damp * inv_r5;
                        let x = r_vec[0];
                        let y = r_vec[1];
                        let z = r_vec[2];
                        let rr = r * r;

                        // Traceless Cartesian components: xx, xy, xz, yy, yz, zz.
                        vqp_ref[i][0] += pref * (3.0 * x * x - rr);
                        vqp_ref[i][1] += pref * (3.0 * x * y);
                        vqp_ref[i][2] += pref * (3.0 * x * z);
                        vqp_ref[i][3] += pref * (3.0 * y * y - rr);
                        vqp_ref[i][4] += pref * (3.0 * y * z);
                        vqp_ref[i][5] += pref * (3.0 * z * z - rr);
                    }
                }
            }
        }
    }

    /// Calculate stress tensor from multipole interactions
    ///
    /// Includes contributions from:
    /// - Charge-dipole interactions
    /// - Dipole-dipole interactions
    /// - Charge-quadrupole interactions
    ///
    /// # Arguments
    /// * `charges` - Atomic charges
    /// * `dipoles` - Atomic dipole moments [n_atoms, 3]
    /// * `quadrupoles` - Atomic quadrupole moments [n_atoms, 6] (xx, xy, xz, yy, yz, zz)
    /// * `positions` - Atomic positions
    ///
    /// # Returns
    /// Stress tensor contribution
    pub fn calculate_sigma(
        &self,
        charges: &[f64],
        dipoles: &[Vector3<f64>],
        quadrupoles: &[[f64; 6]],
        positions: &[Point3<f64>],
    ) -> Result<ndarray::Array2<f64>> {
        let mut sigma = ndarray::Array2::zeros((3, 3));
        let nat = charges.len().min(dipoles.len()).min(positions.len()).min(quadrupoles.len());

        for i in 0..nat {
            for j in (i + 1)..nat {
                let r_vec = positions[i] - positions[j];
                let r = r_vec.norm();

                if r < 1e-10 {
                    continue;
                }

                let r2 = r * r;
                let vec = [r_vec.x, r_vec.y, r_vec.z];

                // Charge-dipole contributions
                if self.max_order >= 1 {
                    let cd_sigma_i = Self::sigma_charge_dipole(charges[i], dipoles[j].into(), vec, r2);
                    let cd_sigma_j = Self::sigma_charge_dipole(charges[j], dipoles[i].into(), [-vec[0], -vec[1], -vec[2]], r2);

                    for ii in 0..3 {
                        for jj in 0..3 {
                            sigma[(ii, jj)] += cd_sigma_i[ii][jj] + cd_sigma_j[ii][jj];
                        }
                    }
                }

                // Dipole-dipole contribution
                if self.max_order >= 1 {
                    let dd_sigma = Self::sigma_dipole_dipole(dipoles[i].into(), dipoles[j].into(), vec, r2);
                    for ii in 0..3 {
                        for jj in 0..3 {
                            sigma[(ii, jj)] += dd_sigma[ii][jj];
                        }
                    }
                }

                // Charge-quadrupole contributions
                if self.max_order >= 2 {
                    let cq_sigma_i = Self::sigma_charge_quadrupole(charges[i], quadrupoles[j], vec, r2);
                    let cq_sigma_j = Self::sigma_charge_quadrupole(charges[j], quadrupoles[i], [-vec[0], -vec[1], -vec[2]], r2);

                    for ii in 0..3 {
                        for jj in 0..3 {
                            sigma[(ii, jj)] += cq_sigma_i[ii][jj] + cq_sigma_j[ii][jj];
                        }
                    }
                }
            }
        }

        Ok(sigma)
    }

    /// Stress from charge-dipole interaction
    fn sigma_charge_dipole(
        q: f64,
        dipole: [f64; 3],
        vec: [f64; 3],
        r2: f64,
    ) -> [[f64; 3]; 3] {
        let r = r2.sqrt();
        let inv_r3 = 1.0 / (r2 * r);
        let inv_r5 = inv_r3 / r2;

        let mu_dot_r = dipole[0] * vec[0] + dipole[1] * vec[1] + dipole[2] * vec[2];

        let mut sigma = [[0.0; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                sigma[i][j] = 3.0 * q * mu_dot_r * vec[i] * vec[j] * inv_r5 - q * (dipole[i] * vec[j] + dipole[j] * vec[i]) * inv_r3;
            }
        }

        sigma
    }

    /// Stress from dipole-dipole interaction
    fn sigma_dipole_dipole(
        dipole1: [f64; 3],
        dipole2: [f64; 3],
        vec: [f64; 3],
        r2: f64,
    ) -> [[f64; 3]; 3] {
        let r = r2.sqrt();
        let inv_r3 = 1.0 / (r2 * r);
        let inv_r5 = inv_r3 / r2;
        let inv_r7 = inv_r5 / r2;

        let mu1_dot_r = dipole1[0] * vec[0] + dipole1[1] * vec[1] + dipole1[2] * vec[2];
        let mu2_dot_r = dipole2[0] * vec[0] + dipole2[1] * vec[1] + dipole2[2] * vec[2];
        let mu1_dot_mu2 = dipole1[0] * dipole2[0] + dipole1[1] * dipole2[1] + dipole1[2] * dipole2[2];

        let mut sigma = [[0.0; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                let term1 = 3.0 * mu1_dot_r * mu2_dot_r * vec[i] * vec[j] * inv_r7;
                let term2 = -mu1_dot_mu2 * vec[i] * vec[j] * inv_r5;
                let term3 = -3.0 * mu1_dot_r * dipole2[i] * vec[j] * inv_r5;
                let term4 = -3.0 * mu2_dot_r * dipole1[j] * vec[i] * inv_r5;
                let term5 = 3.0 * dipole1[i] * dipole2[j] * inv_r3;
                let term6 = 3.0 * (dipole1[i] * vec[j] * mu2_dot_r + dipole2[j] * vec[i] * mu1_dot_r) * inv_r5;

                sigma[i][j] = term1 + term2 + term3 + term4 + term5 + term6;
            }
        }

        sigma
    }

    /// Stress from charge-quadrupole interaction
    fn sigma_charge_quadrupole(
        q: f64,
        quad: [f64; 6], // xx, xy, xz, yy, yz, zz
        vec: [f64; 3],
        r2: f64,
    ) -> [[f64; 3]; 3] {
        let r = r2.sqrt();
        let inv_r3 = 1.0 / (r2 * r);
        let inv_r5 = inv_r3 / r2;
        let inv_r7 = inv_r5 / r2;

        let mut sigma = [[0.0; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                let mut term = 0.0;

                // xx component
                term += quad[0] * (15.0 * vec[0] * vec[0] * vec[i] * vec[j] * inv_r7 - 3.0 * (vec[i] * vec[j] + vec[0] * vec[0] * (if i == j { 1.0 } else { 0.0 })) * inv_r5);
                // xy component
                term += quad[1] * (15.0 * vec[0] * vec[1] * vec[i] * vec[j] * inv_r7 - 3.0 * (vec[0] * vec[j] + vec[1] * vec[i]) * inv_r5);
                // xz component
                term += quad[2] * (15.0 * vec[0] * vec[2] * vec[i] * vec[j] * inv_r7 - 3.0 * (vec[0] * vec[j] + vec[2] * vec[i]) * inv_r5);
                // yy component
                term += quad[3] * (15.0 * vec[1] * vec[1] * vec[i] * vec[j] * inv_r7 - 3.0 * (vec[i] * vec[j] + vec[1] * vec[1] * (if i == j { 1.0 } else { 0.0 })) * inv_r5);
                // yz component
                term += quad[4] * (15.0 * vec[1] * vec[2] * vec[i] * vec[j] * inv_r7 - 3.0 * (vec[1] * vec[j] + vec[2] * vec[i]) * inv_r5);
                // zz component
                term += quad[5] * (15.0 * vec[2] * vec[2] * vec[i] * vec[j] * inv_r7 - 3.0 * (vec[i] * vec[j] + vec[2] * vec[2] * (if i == j { 1.0 } else { 0.0 })) * inv_r5);

                sigma[i][j] = q * term;
            }
        }

        sigma
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::{Point3, Vector3};

    #[test]
    fn test_sigma_charge_dipole() {
        let q = 1.0;
        let dipole = [1.0, 0.0, 0.0];
        let vec = [-1.0, 0.0, 0.0]; // Vector from atom0 to atom1 at (1,0,0)
        let r2 = 1.0;

        let sigma = MultipoleCoulomb::sigma_charge_dipole(q, dipole, vec, r2);

        // Expected value for xx component: 3*1*(-1)*(-1)*(-1)/1 - 1*(1*(-1) + 1*(-1))/1 = -3 + 2 = -1
        assert!((sigma[0][0] - (-1.0)).abs() < 1e-12);
    }

    #[test]
    fn test_sigma_dipole_dipole() {
        let dipole1 = [1.0, 0.0, 0.0];
        let dipole2 = [1.0, 0.0, 0.0];
        let vec = [1.0, 0.0, 0.0];
        let r2 = 1.0;

        let sigma = MultipoleCoulomb::sigma_dipole_dipole(dipole1, dipole2, vec, r2);

        assert!(sigma[0][0].is_finite());
        assert!(sigma[0][1].abs() < 1e-12);
    }

    #[test]
    fn test_calculate_sigma() {
        let coulomb = MultipoleCoulomb::from_gfn2();
        let charges = vec![1.0, -1.0];
        let dipoles = vec![Vector3::new(0.1, 0.0, 0.0), Vector3::new(-0.1, 0.0, 0.0)];
        let quadrupoles = vec![[0.0; 6], [0.0; 6]];
        let positions = vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.0, 0.0, 0.0)];

        let sigma = coulomb.calculate_sigma(&charges, &dipoles, &quadrupoles, &positions).unwrap();

        for i in 0..3 {
            for j in 0..3 {
                assert!(sigma[(i, j)].is_finite());
            }
        }
    }

    #[test]
    fn test_sigma_charge_quadrupole() {
        let q = 1.0;
        let quad = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]; // xx component only
        let vec = [1.0, 0.0, 0.0];
        let r2 = 1.0;

        let sigma = MultipoleCoulomb::sigma_charge_quadrupole(q, quad, vec, r2);

        // The xx component should be significant
        assert!(sigma[0][0].abs() > 1e-8);
    }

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
        let expected = -2.0 * libm::erf(coulomb.damp);

        assert!((energy - expected).abs() < 1e-12);
    }

    #[test]
    fn test_multipole_at_large_distance() {
        let coulomb = MultipoleCoulomb::from_gfn2();
        let charges = vec![1.0, -1.0];
        let dipoles = vec![Vector3::new(0.1, 0.0, 0.0), Vector3::new(-0.1, 0.0, 0.0)];
        let positions = vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(10.0, 0.0, 0.0), // Large distance
        ];

        let total_energy = coulomb.total_multipole_energy(&charges, &dipoles, &positions);

        // At large distances, erf(w*r) ≈ 1, so charge-charge dominates
        let charge_charge_energy = charges[0] * charges[1] / 10.0;

        assert!((total_energy - charge_charge_energy).abs() < 1e-2);
    }

    #[test]
    fn test_accumulate_potential_charge_and_dipole_terms() {
        let coulomb = MultipoleCoulomb::from_gfn2();
        let charges = vec![1.0, -1.0];
        let dipoles = vec![Vector3::new(0.0, 0.0, 0.0), Vector3::new(0.2, 0.0, 0.0)];
        let positions = vec![Point3::new(0.0, 0.0, 0.0), Point3::new(2.0, 0.0, 0.0)];

        let mut vat = vec![0.0; 2];
        let mut vdp = vec![[0.0; 3]; 2];
        let mut vqp = vec![[0.0; 6]; 2];
        coulomb.accumulate_potential(
            &charges,
            &dipoles,
            &positions,
            &mut vat,
            Some(&mut vdp),
            Some(&mut vqp),
        );

        // Atom 0 receives both charge and dipole contribution from atom 1.
        assert!(vat[0].is_finite());
        assert!(vat[0] < 0.0);
        assert!(vdp[0][0].is_finite());
        assert!(vdp[0][0] < 0.0);
        assert!(vqp[0][0].is_finite());
        assert!(vqp[0][0] != 0.0);
    }
}
