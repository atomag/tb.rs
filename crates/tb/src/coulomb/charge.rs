use crate::error::Result;
use mctc::env::Real;
use nalgebra::Point3;
use ndarray::{Array2, Array4};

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
    /// Optional distance screening for the Hubbard term.
    ///
    /// When present, the effective Hubbard value entering the
    /// Mataga-Nishimoto/Klopman-Ohno denominator is scaled as
    /// `gamma_eff(R) = gamma * exp(k_screen * R)`.  This keeps the generic
    /// tblite behavior unchanged for `None` and allows g-xTB SI Eq. 101 to use
    /// `exp(-k^(2),x R) / gamma` in the denominator.
    pub hubbard_screening: Option<Real>,
    /// 4D Hubbard parameter array [mshell, mshell, nid, nid]
    pub hubbard: Option<Array4<Real>>,
    /// Optional atom-resolved shell hardness table `[mshell, nat]` whose pair
    /// Hubbard average is `2.0 / (1.0 / U_i + 1.0 / U_j)`. Avoids allocating an
    /// `O(nat^2)` `(mshell, mshell, nat, nat)` tensor when `U` varies per atom.
    pub shell_hardness: Option<Array2<Real>>,
    /// Atom type mapping for Hubbard lookup `[nat]`.
    pub atom_types: Option<Vec<usize>>,
}

impl ChargeCoulomb {
    /// Empty negative-control model used by isolated method-routing tests.
    #[cfg(test)]
    pub(crate) fn inactive_gxtb_slot() -> Self {
        Self {
            cutoff: 40.0,
            damp: 2.0,
            qref: 0.0,
            rcut: 10.0,
            gexp: 2.0,
            hubbard_screening: None,
            hubbard: None,
            shell_hardness: None,
            atom_types: None,
        }
    }

    pub(crate) fn has_hubbard_source(&self) -> bool {
        self.hubbard.is_some() || self.shell_hardness.is_some()
    }

    /// Set Hubbard parameters from nested Vec [mshell, mshell, nid, nid]
    pub fn set_hubbard_parameters(&mut self, hubbard: Vec<Vec<Vec<Vec<Real>>>>) {
        self.set_hubbard_parameters_from_nested(&hubbard);
    }

    /// Set Hubbard parameters from borrowed nested tables [mshell, mshell, nid, nid].
    pub fn set_hubbard_parameters_from_nested(&mut self, hubbard: &[Vec<Vec<Vec<Real>>>]) {
        let mshell0 = hubbard.len();
        if mshell0 == 0 {
            self.hubbard = None;
            self.atom_types = None;
            return;
        }
        let mshell1 = hubbard[0].len();
        if mshell1 == 0 {
            self.hubbard = None;
            self.atom_types = None;
            return;
        }
        let nid0 = hubbard[0][0].len();
        if nid0 == 0 {
            self.hubbard = None;
            self.atom_types = None;
            return;
        }
        let nid1 = hubbard[0][0][0].len();
        if nid1 == 0 {
            self.hubbard = None;
            self.atom_types = None;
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

    /// Set atom type mapping for Hubbard parameter lookup
    pub fn set_atom_types(&mut self, atom_types: Vec<usize>) {
        self.atom_types = Some(atom_types);
    }

    /// Compute gamma using the general kernel formula
    ///
    /// Reference: tblite/src/tblite/coulomb/charge/effective.f90::get_amat_0d
    ///
    /// For general gexp:
    ///   gamma = 1 / (r^gexp + gam^(-gexp))^(1/gexp)
    ///
    /// For gexp=1.0 (Mataga-Nishimoto):
    ///   gamma = 1 / (r + 1/gam) = gam / (1 + r*gam)
    ///
    /// For gexp=2.0 (Klopman-Ohno):
    ///   gamma = 1 / sqrt(r^2 + 1/gam^2)
    fn gamma_kernel(&self, r: f64, gam: f64) -> f64 {
        if r < 1e-10 {
            // On-site: gamma equals the Hubbard parameter
            return gam;
        }

        let gexp = self.gexp;
        // General formula: gamma = 1 / (r^gexp + gam^(-gexp))^(1/gexp)
        let r_gexp = r.powf(gexp);
        let gam_eff = self
            .hubbard_screening
            .map(|screening| gam * (screening * r).exp())
            .unwrap_or(gam);
        let gam_gexp = gam_eff.powf(-gexp);
        1.0 / (r_gexp + gam_gexp).powf(1.0 / gexp)
    }

    /// Get Hubbard parameter for atom pair (i, j)
    fn get_hubbard(&self, i: usize, j: usize) -> Option<f64> {
        if let Some(shell_hardness) = self.shell_hardness.as_ref() {
            if shell_hardness.nrows() == 0 || i >= shell_hardness.ncols() || j >= shell_hardness.ncols() {
                return None;
            }
            let ui = shell_hardness[[0, i]];
            let uj = shell_hardness[[0, j]];
            return Some(2.0 / (1.0 / ui + 1.0 / uj));
        }
        let hubbard = self.hubbard.as_ref()?;
        let atom_types = self.atom_types.as_ref()?;

        let ti = *atom_types.get(i)?;
        let tj = *atom_types.get(j)?;

        // Hubbard array is [mshell, mshell, nid, nid]
        // For atom-resolved: [1, 1, ntyp, ntyp]
        let mshell0 = hubbard.shape()[0];
        let mshell1 = hubbard.shape()[1];
        let nid = hubbard.shape()[2];

        if mshell0 == 0 || mshell1 == 0 || nid == 0 {
            return None;
        }

        // Bounds check
        let ti = ti.min(nid - 1);
        let tj = tj.min(hubbard.shape()[3] - 1);

        // For atom-resolved, use [0, 0, tj, ti]
        Some(hubbard[(0, 0, tj, ti)])
    }

    /// Compute gamma function
    /// Uses the kernel formula when gexp=1.0 (Mataga-Nishimoto), otherwise uses erf damping
    fn gamma(&self, r: f64, gam: f64) -> f64 {
        if (self.gexp - 1.0).abs() < 1e-10 {
            self.gamma_kernel(r, gam)
        } else {
            self.gamma_erf(r)
        }
    }

    /// Compute Coulomb energy from atomic charges
    pub fn energy(&self, charges: &[f64], coords: &[Point3<f64>]) -> f64 {
        let mut energy = 0.0;

        // Check if we have Hubbard parameters and atom types
        let has_hubbard =
            self.shell_hardness.is_some() || (self.hubbard.is_some() && self.atom_types.is_some());

        for i in 0..charges.len() {
            // On-site contribution (i=j): 0.5 * q_i * gamma_ii * q_i
            let gamma_self = if has_hubbard {
                self.get_hubbard(i, i)
                    .map(|gam| self.gamma(0.0, gam))
                    .unwrap_or_else(|| self.gamma_erf(0.0))
            } else {
                self.gamma_erf(0.0)
            };
            energy += 0.5 * charges[i] * charges[i] * gamma_self;

            for j in (i + 1)..charges.len() {
                let r_ij = (coords[i] - coords[j]).norm();

                // Apply long-range cutoff
                if r_ij > self.rcut {
                    continue;
                }

                // Damped Coulomb interaction
                let gamma = if has_hubbard {
                    self.get_hubbard(i, j)
                        .map(|gam| self.gamma(r_ij, gam))
                        .unwrap_or_else(|| self.gamma_erf(r_ij))
                } else {
                    self.gamma_erf(r_ij)
                };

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
        // Use matrix-based calculation for better Fortran parity
        self.potential_matrix(charges, coords)
    }

    /// Build full Coulomb matrix (like Fortran's get_amat_0d)
    pub fn build_coulomb_matrix(&self, coords: &[Point3<f64>]) -> ndarray::Array2<f64> {
        let nat = coords.len();
        let mut amat = ndarray::Array2::zeros((nat, nat));

        let has_hubbard =
            self.shell_hardness.is_some() || (self.hubbard.is_some() && self.atom_types.is_some());

        // Off-diagonal elements
        for i in 0..nat {
            for j in (i + 1)..nat {
                let r_ij = (coords[i] - coords[j]).norm();

                if r_ij > self.rcut {
                    continue;
                }

                let gamma = if has_hubbard {
                    self.get_hubbard(i, j)
                        .map(|gam| self.gamma(r_ij, gam))
                        .unwrap_or_else(|| self.gamma_erf(r_ij))
                } else {
                    self.gamma_erf(r_ij)
                };

                amat[(i, j)] = gamma;
                amat[(j, i)] = gamma;
            }
        }

        // Diagonal elements (on-site)
        for i in 0..nat {
            let gamma_self = if has_hubbard {
                self.get_hubbard(i, i)
                    .map(|gam| self.gamma(0.0, gam))
                    .unwrap_or_else(|| self.gamma_erf(0.0))
            } else {
                self.gamma_erf(0.0)
            };
            amat[(i, i)] = gamma_self;
        }

        amat
    }

    /// Compute potential using matrix-vector product (like Fortran's symv)
    fn potential_matrix(&self, charges: &[f64], coords: &[Point3<f64>]) -> Vec<f64> {
        let amat = self.build_coulomb_matrix(coords);
        let nat = charges.len();
        let mut potential = vec![0.0; nat];

        // V_i = sum_j A_ij * q_j
        for i in 0..nat {
            let mut sum = 0.0;
            for j in 0..nat {
                sum += amat[(i, j)] * charges[j];
            }
            potential[i] = sum;
        }

        potential
    }

    /// Compute energy using matrix (like Fortran: E = 0.5 * q^T * A * q)
    pub fn energy_matrix(&self, charges: &[f64], coords: &[Point3<f64>]) -> f64 {
        let amat = self.build_coulomb_matrix(coords);
        let nat = charges.len();
        let mut energy = 0.0;

        // E = 0.5 * sum_{i,j} q_i * A_ij * q_j
        for i in 0..nat {
            for j in 0..nat {
                energy += charges[i] * amat[(i, j)] * charges[j];
            }
        }
        energy * 0.5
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
    /// * `charges` - Atomic charges `[n_atoms]`.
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
