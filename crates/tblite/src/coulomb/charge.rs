use anyhow::Result;
use mctc::env::Real;
use nalgebra::Point3;
use ndarray::Array4;

/// Coulomb interaction between atomic charges
#[derive(Debug, Clone)]
pub struct ChargeCoulomb {
    /// Cutoff radius for direct sum
    pub cutoff: Real,
    /// Damping parameter for short-range
    pub damp: Real,
    /// Average charge for reference
    pub qref: Real,
    /// Long-range cutoff for Hubbard
    pub rcut: Real,
    /// Coulomb kernel exponent
    pub gexp: Real,
    /// 4D Hubbard parameter array [mshell, mshell, nid, nid]
    pub hubbard: Option<Array4<Real>>,
}

impl ChargeCoulomb {
    /// Create from GFN2 parameters
    pub fn from_gfn2() -> Self {
        Self {
            cutoff: 40.0, // Bohr
            damp: 2.0,
            qref: 0.0,
            rcut: 10.0,    // Long-range cutoff (from Fortran: rcut=10.0_wp)
            gexp: 2.0,     // Coulomb kernel exponent
            hubbard: None, // 4D Hubbard array, populated later
        }
    }

    /// Create from GFN1 parameters.
    pub fn from_gfn1() -> Self {
        Self {
            cutoff: 40.0, // Bohr
            damp: 2.0,
            qref: 0.0,
            rcut: 10.0, // Long-range cutoff
            gexp: 2.0,
            hubbard: None,
        }
    }

    /// Create from IPEA1 parameters.
    pub fn from_ipea1() -> Self {
        Self {
            cutoff: 40.0, // Bohr
            damp: 2.0,
            qref: 0.0,
            rcut: 10.0, // Long-range cutoff
            gexp: 2.0,
            hubbard: None,
        }
    }

    /// Set Hubbard parameters from nested Vec [mshell, mshell, nid, nid]
    pub fn set_hubbard_parameters(&mut self, hubbard: Vec<Vec<Vec<Vec<Real>>>>) {
        let mshell0 = hubbard.len();
        if mshell0 == 0 {
            self.hubbard = None;
            return;
        }
        let mshell1 = hubbard[0].len();
        if mshell1 == 0 {
            self.hubbard = None;
            return;
        }
        let nid0 = hubbard[0][0].len();
        if nid0 == 0 {
            self.hubbard = None;
            return;
        }
        let nid1 = hubbard[0][0][0].len();
        if nid1 == 0 {
            self.hubbard = None;
            return;
        }

        // Convert nested Vec to ndarray Array4
        let mut array = Array4::zeros((mshell0, mshell1, nid0, nid1));
        for m0 in 0..mshell0 {
            for m1 in 0..mshell1 {
                for i in 0..nid0 {
                    for j in 0..nid1 {
                        array[(m0, m1, i, j)] = hubbard[m0][m1][i][j];
                    }
                }
            }
        }
        self.hubbard = Some(array);
    }

    /// Compute Coulomb energy from atomic charges
    pub fn energy(&self, charges: &[f64], coords: &[Point3<f64>]) -> f64 {
        let mut energy = 0.0;
        let gamma_self = self.gamma_erf(0.0);

        for i in 0..charges.len() {
            // On-site contribution (i=j): 0.5 * q_i * gamma_ii * q_i
            energy += 0.5 * charges[i] * charges[i] * gamma_self;

            for j in (i + 1)..charges.len() {
                let r_ij = (coords[i] - coords[j]).norm();

                // Apply long-range cutoff
                if r_ij > self.rcut {
                    continue;
                }

                // Damped Coulomb interaction
                let gamma = self.gamma_erf(r_ij);

                energy += charges[i] * charges[j] * gamma;
            }
        }

        energy
    }

    /// Compute gamma function (damped 1/r)
    /// Uses error function damping: erf(w*r)/r
    fn gamma_erf(&self, r: f64) -> f64 {
        if r < 1e-10 {
            // Limit as r->0: 2*w/sqrt(pi)
            return 2.0 * self.damp / std::f64::consts::PI.sqrt();
        }

        libm::erf(self.damp * r) / r
    }

    /// Compute Coulomb potential at each atom
    pub fn potential(&self, charges: &[f64], coords: &[Point3<f64>]) -> Vec<f64> {
        let mut potential = vec![0.0; charges.len()];
        let gamma_self = self.gamma_erf(0.0);

        for i in 0..charges.len() {
            // On-site potential contribution A_ii * q_i
            potential[i] += charges[i] * gamma_self;

            for j in 0..charges.len() {
                if i == j {
                    continue;
                }

                let r_ij = (coords[i] - coords[j]).norm();

                // Apply long-range cutoff
                if r_ij > self.rcut {
                    continue;
                }

                let gamma = self.gamma_erf(r_ij);

                potential[i] += charges[j] * gamma;
            }
        }

        potential
    }

    /// Compute gradient of Coulomb energy
    pub fn gradient(&self, charges: &[f64], coords: &[Point3<f64>]) -> Vec<Point3<f64>> {
        let mut gradient = vec![Point3::origin(); coords.len()];

        for i in 0..charges.len() {
            for j in (i + 1)..charges.len() {
                let r_vec = coords[i] - coords[j];
                let r = r_vec.norm();

                // Derivative of gamma_erf
                let dgamma = self.dgamma_erf(r);

                let factor = charges[i] * charges[j] * dgamma / r;

                gradient[i] += r_vec * factor;
                gradient[j] -= r_vec * factor;
            }
        }

        gradient
    }

    /// Derivative of gamma function
    fn dgamma_erf(&self, r: f64) -> f64 {
        if r < 1e-10 {
            return 0.0;
        }

        let w = self.damp;
        // d/dr [erf(w*r)/r] = (2*w/sqrt(pi)*exp(-w^2*r^2)*r - erf(w*r)) / r^2
        let exp_term = (2.0 * w / std::f64::consts::PI.sqrt()) * (-w * w * r * r).exp();
        (exp_term * r - libm::erf(w * r)) / (r * r)
    }

    /// Calculate stress tensor contribution from charge interactions
    ///
    /// # Formula
    /// sigma_ij = sum_ab (dE/dr_ab) * r_ab_i * r_ab_j / r_ab
    ///          = sum_ab (q_a * q_b / r_ab^3) * r_ab_i * r_ab_j
    ///
    /// # Arguments
    /// * `charges` - Atomic charges [n_atoms]
    /// * `positions` - Atomic positions [n_atoms, 3]
    ///
    /// # Returns
    /// Stress tensor contribution (3x3)
    pub fn calculate_sigma(
        &self,
        charges: &[f64],
        positions: &[Point3<f64>],
    ) -> Result<ndarray::Array2<f64>> {
        let mut sigma = ndarray::Array2::zeros((3, 3));

        for i in 0..charges.len() {
            for j in (i + 1)..charges.len() {
                let r_vec = positions[i] - positions[j];
                let r = r_vec.norm();

                if r < 1e-10 {
                    continue;
                }

                let r2 = r * r;
                let vec = [r_vec.x, r_vec.y, r_vec.z];

                let pair_sigma = Self::sigma_pair_charge(charges[i], charges[j], vec, r2);
                for ii in 0..3 {
                    for jj in 0..3 {
                        sigma[(ii, jj)] += pair_sigma[ii][jj];
                    }
                }
            }
        }

        Ok(sigma)
    }

    /// Calculate stress contribution from a single charge pair
    fn sigma_pair_charge(qi: f64, qj: f64, vec: [f64; 3], r2: f64) -> [[f64; 3]; 3] {
        let r = r2.sqrt();
        let inv_r3 = 1.0 / (r2 * r);

        let mut sigma = [[0.0; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                sigma[i][j] = qi * qj * inv_r3 * vec[i] * vec[j];
            }
        }

        sigma
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::Point3;

    #[test]
    fn test_charge_charge_energy() {
        let coulomb = ChargeCoulomb::from_gfn2();
        let charges = vec![1.0, -1.0];
        let coords = vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.0, 0.0, 0.0)];

        let energy = coulomb.energy(&charges, &coords);

        let expected = coulomb.gamma_erf(0.0) - coulomb.gamma_erf(1.0);
        assert!((energy - expected).abs() < 1e-12);
    }

    #[test]
    fn test_rcut_truncates_long_range_interactions() {
        let mut coulomb = ChargeCoulomb::from_gfn2();
        coulomb.rcut = 5.0; // Set short cutoff for test
        let charges = vec![1.0, -1.0];

        // Distance within cutoff
        let coords_close = vec![Point3::new(0.0, 0.0, 0.0), Point3::new(3.0, 0.0, 0.0)];
        let energy_close = coulomb.energy(&charges, &coords_close);
        assert!(energy_close.abs() > 1e-10);

        // Distance beyond cutoff
        let coords_far = vec![Point3::new(0.0, 0.0, 0.0), Point3::new(10.0, 0.0, 0.0)];
        let energy_far = coulomb.energy(&charges, &coords_far);
        let gamma_self = coulomb.gamma_erf(0.0);
        assert!((energy_far - gamma_self).abs() < 1e-12);

        // Check potential also respects cutoff
        let pot_close = coulomb.potential(&charges, &coords_close);
        assert!(pot_close[0].abs() > 1e-10);

        let pot_far = coulomb.potential(&charges, &coords_far);
        assert!((pot_far[0] - gamma_self).abs() < 1e-12);
        assert!((pot_far[1] + gamma_self).abs() < 1e-12);
    }

    #[test]
    fn test_gradient() {
        let coulomb = ChargeCoulomb::from_gfn2();
        let charges = vec![1.0, -1.0];
        let coords = vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.0, 0.0, 0.0)];

        let gradient = coulomb.gradient(&charges, &coords);

        // This routine returns dE/dx (not force = -dE/dx):
        // for opposite charges, moving atom 1 toward atom 2 lowers energy -> dE/dx < 0.
        assert!(gradient[0][0] < 0.0);
        assert!((gradient[0][1]).abs() < 1e-8);
        assert!((gradient[0][2]).abs() < 1e-8);

        assert!(gradient[1][0] > 0.0);
    }

    #[test]
    fn test_sigma_charge_charge() {
        let coulomb = ChargeCoulomb::from_gfn2();
        let charges = vec![1.0, -1.0];
        let coords = vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.0, 0.0, 0.0)];

        let sigma = coulomb.calculate_sigma(&charges, &coords).unwrap();

        // Expected stress tensor (only xx component should be significant)
        assert!((sigma[(0, 0)] - (-1.0)).abs() < 1e-2); // Main diagonal
        assert!(sigma[(0, 1)].abs() < 1e-8); // Off-diagonal
        assert!(sigma[(0, 2)].abs() < 1e-8); // Off-diagonal
        assert!(sigma[(1, 0)].abs() < 1e-8); // Off-diagonal
        assert!(sigma[(1, 1)].abs() < 1e-8); // Off-diagonal
        assert!(sigma[(1, 2)].abs() < 1e-8); // Off-diagonal
        assert!(sigma[(2, 0)].abs() < 1e-8); // Off-diagonal
        assert!(sigma[(2, 1)].abs() < 1e-8); // Off-diagonal
        assert!(sigma[(2, 2)].abs() < 1e-8); // Off-diagonal
    }

    #[test]
    fn test_sigma_pair_charge() {
        let qi = 1.0;
        let qj = -1.0;
        let vec = [1.0, 0.0, 0.0];
        let r2 = 1.0;

        let sigma = ChargeCoulomb::sigma_pair_charge(qi, qj, vec, r2);

        // Expected value for xx component
        assert!((sigma[0][0] - (-1.0)).abs() < 1e-12);
    }
}
