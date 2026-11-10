//! Ewald summation for periodic Coulomb interactions
//!
//! Reference: tblite/src/tblite/coulomb/ewald.f90
//!
//! Provides utilities for computing electrostatic interactions in periodic
//! systems using Ewald summation with real/reciprocal space splitting.

use nalgebra::{Point3, Vector3};
use ndarray::Array2;

use mctc::env::{Error, Real, Result};

/// Ewald summation parameters and state
#[derive(Debug, Clone)]
pub struct EwaldSummation {
    /// Ewald splitting parameter (units of 1/length)
    pub alpha: Real,
    /// Real-space cutoff radius
    pub cutoff_real: Real,
    /// Reciprocal-space cutoff
    pub cutoff_recip: Real,
    /// Lattice vectors [3, 3] (columns are lattice vectors)
    pub lattice: Array2<Real>,
    /// Reciprocal lattice vectors [3, 3]
    pub recip_lattice: Array2<Real>,
    /// Unit cell volume
    pub volume: Real,
    /// Maximum number of real-space cells to sum
    pub ncell_real: [usize; 3],
    /// Maximum number of reciprocal-space cells to sum
    pub ncell_recip: [usize; 3],
    /// Tolerance for convergence
    pub tolerance: Real,
}

/// Trait for Ewald interaction terms
///
/// Different interaction terms (1/r, 1/r², etc.) have different
/// Ewald summation formulas.
pub trait EwaldTerm: Send + Sync {
    /// Real-space interaction value
    fn real_space_value(r: Real, alpha: Real) -> Real;

    /// Reciprocal-space interaction value
    fn recip_space_value(k: Real, alpha: Real, volume: Real) -> Real;

    /// Self-energy correction
    fn self_energy(alpha: Real) -> Real;

    /// Order of singularity (1 for 1/r, 2 for 1/r², etc.)
    fn order() -> usize;
}

/// 1/r Coulomb interaction term
pub struct CoulombTerm;

impl EwaldTerm for CoulombTerm {
    fn real_space_value(r: Real, alpha: Real) -> Real {
        let a_r = alpha * r;
        libm::erfc(a_r) / r
    }

    fn recip_space_value(k: Real, alpha: Real, volume: Real) -> Real {
        let four_pi = 4.0 * std::f64::consts::PI;
        let k_sq = k * k;
        let alpha_sq = alpha * alpha;
        let factor = (-k_sq / (4.0 * alpha_sq)).exp();
        four_pi * factor / (volume * k_sq)
    }

    fn self_energy(alpha: Real) -> Real {
        let pi = std::f64::consts::PI;
        let sqrt_pi = pi.sqrt();
        -alpha / sqrt_pi
    }

    fn order() -> usize {
        1
    }
}

/// 1/r² interaction term (for multipole interactions)
pub struct DipoleDipoleTerm;

impl EwaldTerm for DipoleDipoleTerm {
    fn real_space_value(r: Real, alpha: Real) -> Real {
        let arg = alpha * r;
        let arg_sq = arg * arg;
        let exp_arg_sq = (-arg_sq).exp();
        let erfc_arg = libm::erfc(arg);
        let two_sqrt_pi = 2.0 / std::f64::consts::PI.sqrt();

        (two_sqrt_pi * arg * exp_arg_sq + erfc_arg) / (r * r * r)
    }

    fn recip_space_value(k: Real, alpha: Real, volume: Real) -> Real {
        let four_pi = 4.0 * std::f64::consts::PI;
        let k_sq = k * k;
        let alpha_sq = alpha * alpha;
        let factor = (-k_sq / (4.0 * alpha_sq)).exp();

        four_pi * factor / volume
    }

    fn self_energy(alpha: Real) -> Real {
        // Different self-energy for 1/r²
        let pi = std::f64::consts::PI;
        let sqrt_pi = pi.sqrt();
        -2.0 * alpha * alpha * alpha / (3.0 * sqrt_pi)
    }

    fn order() -> usize {
        2
    }
}

impl EwaldSummation {
    /// Create a new Ewald summation for a given lattice
    ///
    /// # Arguments
    /// * `lattice` - Lattice vectors as columns [3, 3]
    /// * `accuracy` - Desired accuracy (e.g., 1e-6)
    ///
    /// # Returns
    /// * `EwaldSummation` instance with optimal parameters
    pub fn new(lattice: &Array2<Real>, accuracy: Real) -> Result<Self> {
        let volume = Self::calculate_volume(lattice)?;
        let recip_lattice = Self::calculate_reciprocal_lattice(lattice, volume)?;

        // Search for optimal alpha
        let alpha = Self::search_alpha(lattice, &recip_lattice, volume, accuracy)?;

        // Calculate cutoffs based on accuracy
        let cutoff_real = Self::calculate_real_cutoff(alpha, accuracy)?;
        let cutoff_recip = Self::calculate_reciprocal_cutoff(alpha, volume, accuracy)?;

        // Estimate number of cells needed
        let a_min = Self::min_lattice_spacing(lattice)?;
        let ncell_real = [
            (cutoff_real / a_min).ceil() as usize + 1,
            (cutoff_real / a_min).ceil() as usize + 1,
            (cutoff_real / a_min).ceil() as usize + 1,
        ];

        let b_min = Self::min_lattice_spacing(&recip_lattice)?;
        let ncell_recip = [
            (cutoff_recip / b_min).ceil() as usize + 1,
            (cutoff_recip / b_min).ceil() as usize + 1,
            (cutoff_recip / b_min).ceil() as usize + 1,
        ];

        Ok(Self {
            alpha,
            cutoff_real,
            cutoff_recip,
            lattice: lattice.clone(),
            recip_lattice,
            volume,
            ncell_real,
            ncell_recip,
            tolerance: accuracy,
        })
    }

    /// Calculate the electrostatic energy using Ewald summation
    ///
    /// # Type Parameters
    /// * `T` - Ewald interaction term type
    ///
    /// # Arguments
    /// * `charges` - Atomic charges
    /// * `positions` - Atomic positions
    ///
    /// # Returns
    /// * Total electrostatic energy
    pub fn compute_energy<T: EwaldTerm>(
        &self,
        charges: &[Real],
        positions: &[Point3<Real>],
    ) -> Result<Real> {
        if charges.len() != positions.len() {
            return Err(Error::InvalidInput(format!(
                "Charges ({}) and positions ({}) must have same length",
                charges.len(),
                positions.len()
            )));
        }

        let _nat = charges.len();

        // Real-space sum
        let real_energy = self.real_space_sum::<T>(charges, positions)?;

        // Reciprocal-space sum
        let recip_energy = self.reciprocal_space_sum::<T>(charges, positions)?;

        // Self-energy correction
        let self_energy = Self::self_energy_correction::<T>(charges, self.alpha);

        // Dipole correction (for charged systems)
        let dipole_correction = self.dipole_correction(charges, positions)?;

        let total = real_energy + recip_energy + self_energy + dipole_correction;

        Ok(total)
    }

    /// Real-space sum for Ewald summation
    fn real_space_sum<T: EwaldTerm>(
        &self,
        charges: &[Real],
        positions: &[Point3<Real>],
    ) -> Result<Real> {
        let nat = charges.len();
        let mut energy = 0.0;

        // Sum over all atom pairs
        for iat in 0..nat {
            for jat in 0..nat {
                // Skip self-interaction for iat == jat (handled by self-energy)
                if iat == jat {
                    continue;
                }

                let qi = charges[iat];
                let qj = charges[jat];
                let pos_i = positions[iat];
                let pos_j = positions[jat];

                // Sum over lattice translations in real space
                for nx in -(self.ncell_real[0] as isize)..=(self.ncell_real[0] as isize) {
                    for ny in -(self.ncell_real[1] as isize)..=(self.ncell_real[1] as isize) {
                        for nz in -(self.ncell_real[2] as isize)..=(self.ncell_real[2] as isize) {
                            // Calculate translation vector
                            let trans = [
                                nx as Real * self.lattice[[0, 0]]
                                    + ny as Real * self.lattice[[0, 1]]
                                    + nz as Real * self.lattice[[0, 2]],
                                nx as Real * self.lattice[[1, 0]]
                                    + ny as Real * self.lattice[[1, 1]]
                                    + nz as Real * self.lattice[[1, 2]],
                                nx as Real * self.lattice[[2, 0]]
                                    + ny as Real * self.lattice[[2, 1]]
                                    + nz as Real * self.lattice[[2, 2]],
                            ];

                            // Distance with translation
                            let dx = pos_i.x - pos_j.x - trans[0];
                            let dy = pos_i.y - pos_j.y - trans[1];
                            let dz = pos_i.z - pos_j.z - trans[2];
                            let r = (dx * dx + dy * dy + dz * dz).sqrt();

                            if r > self.cutoff_real {
                                continue;
                            }

                            // Ewald real-space term (using generic trait)
                            let er = T::real_space_value(r, self.alpha);
                            energy += 0.5 * qi * qj * er;
                        }
                    }
                }
            }
        }

        Ok(energy)
    }

    /// Reciprocal-space sum for Ewald summation
    fn reciprocal_space_sum<T: EwaldTerm>(
        &self,
        charges: &[Real],
        positions: &[Point3<Real>],
    ) -> Result<Real> {
        let nat = charges.len();
        let mut energy = 0.0;

        // Sum over reciprocal lattice vectors
        for nx in -(self.ncell_recip[0] as isize)..=(self.ncell_recip[0] as isize) {
            for ny in -(self.ncell_recip[1] as isize)..=(self.ncell_recip[1] as isize) {
                for nz in -(self.ncell_recip[2] as isize)..=(self.ncell_recip[2] as isize) {
                    // Skip k=0 (handled separately or excluded)
                    if nx == 0 && ny == 0 && nz == 0 {
                        continue;
                    }

                    // Calculate reciprocal lattice vector
                    let k_vec = [
                        nx as Real * self.recip_lattice[[0, 0]]
                            + ny as Real * self.recip_lattice[[0, 1]]
                            + nz as Real * self.recip_lattice[[0, 2]],
                        nx as Real * self.recip_lattice[[1, 0]]
                            + ny as Real * self.recip_lattice[[1, 1]]
                            + nz as Real * self.recip_lattice[[1, 2]],
                        nx as Real * self.recip_lattice[[2, 0]]
                            + ny as Real * self.recip_lattice[[2, 1]]
                            + nz as Real * self.recip_lattice[[2, 2]],
                    ];

                    let k =
                        (k_vec[0] * k_vec[0] + k_vec[1] * k_vec[1] + k_vec[2] * k_vec[2]).sqrt();

                    if k > self.cutoff_recip {
                        continue;
                    }

                    // Calculate structure factor
                    let mut cos_sum = 0.0;
                    let mut sin_sum = 0.0;

                    for iat in 0..nat {
                        let qi = charges[iat];
                        let pos = positions[iat];
                        let kr = k_vec[0] * pos.x + k_vec[1] * pos.y + k_vec[2] * pos.z;

                        cos_sum += qi * kr.cos();
                        sin_sum += qi * kr.sin();
                    }

                    let structure_factor_sq = cos_sum * cos_sum + sin_sum * sin_sum;

                    // Ewald reciprocal-space term
                    let ek = T::recip_space_value(k, self.alpha, self.volume);
                    energy += structure_factor_sq * ek;
                }
            }
        }

        Ok(energy)
    }

    /// Self-energy correction for Ewald summation
    fn self_energy_correction<T: EwaldTerm>(charges: &[Real], alpha: Real) -> Real {
        let mut self_energy = 0.0;

        for qi in charges {
            self_energy += qi * qi * T::self_energy(alpha);
        }

        self_energy
    }

    /// Dipole correction for charged systems
    fn dipole_correction(&self, charges: &[Real], positions: &[Point3<Real>]) -> Result<Real> {
        // Calculate total charge
        let total_charge: Real = charges.iter().sum();

        if total_charge.abs() < 1e-12 {
            return Ok(0.0);
        }

        // Calculate dipole moment
        let mut dipole = Vector3::zeros();
        for (iat, qi) in charges.iter().enumerate() {
            let pos = positions[iat];
            dipole += *qi * Vector3::new(pos.x, pos.y, pos.z);
        }

        // Dipole correction energy (depends on boundary conditions)
        // For conducting boundary conditions (tinfoil model), the correction is:
        // E_dipole = 2π / (2ε + 1) * |dipole|² / V
        // For vacuum boundary (ε = 1), this becomes:
        // E_dipole = 2π / 3 * |dipole|² / V

        let dipole_sq = dipole.dot(&dipole);
        let two_pi = 2.0 * std::f64::consts::PI;

        let energy = two_pi * dipole_sq / (3.0 * self.volume);

        Ok(energy)
    }

    /// Calculate the electrostatic potential on each atom
    pub fn compute_potential<T: EwaldTerm>(
        &self,
        charges: &[Real],
        positions: &[Point3<Real>],
    ) -> Result<Vec<Real>> {
        if charges.len() != positions.len() {
            return Err(Error::InvalidInput(format!(
                "Charges ({}) and positions ({}) must have same length",
                charges.len(),
                positions.len()
            )));
        }

        let nat = charges.len();
        let mut potential = vec![0.0; nat];

        // Real-space potential
        let real_pot = self.real_space_potential::<T>(charges, positions)?;
        for iat in 0..nat {
            potential[iat] += real_pot[iat];
        }

        // Reciprocal-space potential
        let recip_pot = self.reciprocal_space_potential::<T>(charges, positions)?;
        for iat in 0..nat {
            potential[iat] += recip_pot[iat];
        }

        // Self-energy correction (for potential, it's just T::self_energy(alpha) * q_i)
        for iat in 0..nat {
            potential[iat] += charges[iat] * T::self_energy(self.alpha);
        }

        Ok(potential)
    }

    /// Real-space contribution to potential
    fn real_space_potential<T: EwaldTerm>(
        &self,
        charges: &[Real],
        positions: &[Point3<Real>],
    ) -> Result<Vec<Real>> {
        let nat = charges.len();
        let mut pot = vec![0.0; nat];

        for iat in 0..nat {
            let _qi = charges[iat];
            let pos_i = positions[iat];

            for jat in 0..nat {
                if iat == jat {
                    continue;
                }

                let qj = charges[jat];
                let pos_j = positions[jat];

                for nx in -(self.ncell_real[0] as isize)..=(self.ncell_real[0] as isize) {
                    for ny in -(self.ncell_real[1] as isize)..=(self.ncell_real[1] as isize) {
                        for nz in -(self.ncell_real[2] as isize)..=(self.ncell_real[2] as isize) {
                            if nx == 0 && ny == 0 && nz == 0 && iat == jat {
                                continue;
                            }

                            let trans = [
                                nx as Real * self.lattice[[0, 0]]
                                    + ny as Real * self.lattice[[0, 1]]
                                    + nz as Real * self.lattice[[0, 2]],
                                nx as Real * self.lattice[[1, 0]]
                                    + ny as Real * self.lattice[[1, 1]]
                                    + nz as Real * self.lattice[[1, 2]],
                                nx as Real * self.lattice[[2, 0]]
                                    + ny as Real * self.lattice[[2, 1]]
                                    + nz as Real * self.lattice[[2, 2]],
                            ];

                            let dx = pos_i.x - pos_j.x - trans[0];
                            let dy = pos_i.y - pos_j.y - trans[1];
                            let dz = pos_i.z - pos_j.z - trans[2];
                            let r = (dx * dx + dy * dy + dz * dz).sqrt();

                            if r > self.cutoff_real {
                                continue;
                            }

                            let er = T::real_space_value(r, self.alpha);
                            pot[iat] += qj * er;
                        }
                    }
                }
            }
        }

        Ok(pot)
    }

    /// Reciprocal-space contribution to potential
    fn reciprocal_space_potential<T: EwaldTerm>(
        &self,
        charges: &[Real],
        positions: &[Point3<Real>],
    ) -> Result<Vec<Real>> {
        let nat = charges.len();
        let mut pot = vec![0.0; nat];

        for nx in -(self.ncell_recip[0] as isize)..=(self.ncell_recip[0] as isize) {
            for ny in -(self.ncell_recip[1] as isize)..=(self.ncell_recip[1] as isize) {
                for nz in -(self.ncell_recip[2] as isize)..=(self.ncell_recip[2] as isize) {
                    if nx == 0 && ny == 0 && nz == 0 {
                        continue;
                    }

                    let k_vec = [
                        nx as Real * self.recip_lattice[[0, 0]]
                            + ny as Real * self.recip_lattice[[0, 1]]
                            + nz as Real * self.recip_lattice[[0, 2]],
                        nx as Real * self.recip_lattice[[1, 0]]
                            + ny as Real * self.recip_lattice[[1, 1]]
                            + nz as Real * self.recip_lattice[[1, 2]],
                        nx as Real * self.recip_lattice[[2, 0]]
                            + ny as Real * self.recip_lattice[[2, 1]]
                            + nz as Real * self.recip_lattice[[2, 2]],
                    ];

                    let k =
                        (k_vec[0] * k_vec[0] + k_vec[1] * k_vec[1] + k_vec[2] * k_vec[2]).sqrt();

                    if k > self.cutoff_recip {
                        continue;
                    }

                    let mut cos_sum = 0.0;
                    let mut sin_sum = 0.0;
                    let mut cos_terms = vec![0.0; nat];
                    let mut sin_terms = vec![0.0; nat];

                    for iat in 0..nat {
                        let qi = charges[iat];
                        let pos = positions[iat];
                        let kr = k_vec[0] * pos.x + k_vec[1] * pos.y + k_vec[2] * pos.z;
                        let cos_kr = kr.cos();
                        let sin_kr = kr.sin();
                        cos_sum += qi * cos_kr;
                        sin_sum += qi * sin_kr;
                        cos_terms[iat] = cos_kr;
                        sin_terms[iat] = sin_kr;
                    }

                    let ek = T::recip_space_value(k, self.alpha, self.volume);

                    for iat in 0..nat {
                        let pot_contribution =
                            ek * (cos_sum * cos_terms[iat] + sin_sum * sin_terms[iat]);
                        pot[iat] += pot_contribution;
                    }
                }
            }
        }

        Ok(pot)
    }

    /// Analytic Ewald forces are not implemented; periodic effective-Coulomb derivatives
    /// fail instead of falling back to finite differences.
    pub fn compute_forces<T: EwaldTerm>(
        &self,
        _charges: &[Real],
        _positions: &[Point3<Real>],
    ) -> Result<Vec<Vector3<Real>>> {
        Err(Error::InvalidInput(
            "periodic effective-Coulomb Ewald forces are not implemented analytically".into(),
        ))
    }

    /// Finite-difference test oracle: electrostatic force (-dE/dR) on each atom.
    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn compute_forces_fd_oracle<T: EwaldTerm>(
        &self,
        charges: &[Real],
        positions: &[Point3<Real>],
    ) -> Result<Vec<Vector3<Real>>> {
        let nat = charges.len();
        let mut forces = vec![Vector3::zeros(); nat];
        // Central finite differences over the full Ewald energy expression
        // (real + reciprocal + self), so reciprocal contributions are included.
        let h = 1e-6;
        for iat in 0..nat {
            for coord in 0..3 {
                let mut pos_plus = positions.to_vec();
                let mut pos_minus = positions.to_vec();

                let pos_i = positions[iat];
                match coord {
                    0 => {
                        pos_plus[iat] = Point3::new(pos_i.x + h, pos_i.y, pos_i.z);
                        pos_minus[iat] = Point3::new(pos_i.x - h, pos_i.y, pos_i.z);
                    }
                    1 => {
                        pos_plus[iat] = Point3::new(pos_i.x, pos_i.y + h, pos_i.z);
                        pos_minus[iat] = Point3::new(pos_i.x, pos_i.y - h, pos_i.z);
                    }
                    2 => {
                        pos_plus[iat] = Point3::new(pos_i.x, pos_i.y, pos_i.z + h);
                        pos_minus[iat] = Point3::new(pos_i.x, pos_i.y, pos_i.z - h);
                    }
                    _ => unreachable!(),
                }

                let e_plus = self.compute_energy::<T>(charges, &pos_plus)?;
                let e_minus = self.compute_energy::<T>(charges, &pos_minus)?;
                forces[iat][coord] = -(e_plus - e_minus) / (2.0 * h);
            }
        }

        Ok(forces)
    }

    /// Search for optimal Ewald splitting parameter
    ///
    /// The optimal alpha minimizes the total computational cost while
    /// maintaining the desired accuracy. This occurs when the real-space
    /// and reciprocal-space errors are approximately equal.
    fn search_alpha(
        lattice: &Array2<Real>,
        recip_lattice: &Array2<Real>,
        volume: Real,
        tolerance: Real,
    ) -> Result<Real> {
        // Minimum real-space lattice spacing
        let a_min = Self::min_lattice_spacing(lattice)?;

        // Minimum reciprocal-space lattice spacing
        let b_min = Self::min_lattice_spacing(recip_lattice)?;

        // Initial guess for alpha
        let alpha0 = (std::f64::consts::PI * b_min / a_min).sqrt();

        // Search bounds
        let mut alpha_low = alpha0 * 0.1;
        let mut alpha_high = alpha0 * 10.0;

        // Binary search for optimal alpha
        let max_iter = 50;
        let mut alpha = alpha0;

        for _ in 0..max_iter {
            // Estimate errors
            let real_error = Self::estimate_real_error(alpha, a_min, tolerance)?;
            let recip_error = Self::estimate_reciprocal_error(alpha, b_min, volume, tolerance)?;

            let diff = real_error - recip_error;

            if diff.abs() < tolerance {
                // Converged
                break;
            }

            if diff > 0.0 {
                // Real-space error too large, increase alpha
                alpha_low = alpha;
                alpha = (alpha + alpha_high) / 2.0;
            } else {
                // Reciprocal-space error too large, decrease alpha
                alpha_high = alpha;
                alpha = (alpha_low + alpha) / 2.0;
            }
        }

        Ok(alpha)
    }

    /// Estimate real-space truncation error
    fn estimate_real_error(alpha: Real, a_min: Real, _tolerance: Real) -> Result<Real> {
        // Error ~ erfc(αr_cut) / r_cut
        // For a_min as cutoff
        let a_r = alpha * a_min;
        let erfc_ar = libm::erfc(a_r);
        let error = erfc_ar / a_min;

        Ok(error)
    }

    /// Estimate reciprocal-space truncation error
    fn estimate_reciprocal_error(
        alpha: Real,
        b_min: Real,
        volume: Real,
        _tolerance: Real,
    ) -> Result<Real> {
        // Error ~ exp(-k²/(4α²)) / (V k²)
        // For b_min as cutoff
        let k = b_min;
        let k_sq = k * k;
        let alpha_sq = alpha * alpha;
        let factor = (-k_sq / (4.0 * alpha_sq)).exp();

        let error = factor / (volume * k_sq);

        Ok(error)
    }

    /// Calculate real-space cutoff for desired accuracy
    fn calculate_real_cutoff(alpha: Real, tolerance: Real) -> Result<Real> {
        // Find r such that erfc(αr) / r ≈ tolerance
        // Use iterative approach
        let mut r = 1.0 / alpha;
        let max_iter = 100;

        for _ in 0..max_iter {
            let a_r = alpha * r;
            let erfc_ar = libm::erfc(a_r);
            let error = erfc_ar / r;

            if (error - tolerance).abs() < tolerance * 0.1 {
                break;
            }

            // Adjust r
            if error > tolerance {
                r *= 1.1;
            } else {
                r *= 0.95;
            }
        }

        Ok(r)
    }

    /// Calculate reciprocal-space cutoff for desired accuracy
    fn calculate_reciprocal_cutoff(alpha: Real, volume: Real, tolerance: Real) -> Result<Real> {
        // Find k such that exp(-k²/(4α²)) / (Vk²) ≈ tolerance
        // Use iterative approach
        let mut k = 2.0 * alpha;
        let max_iter = 100;

        for _ in 0..max_iter {
            let k_sq = k * k;
            let alpha_sq = alpha * alpha;
            let factor = (-k_sq / (4.0 * alpha_sq)).exp();
            let error = factor / (volume * k_sq);

            if (error - tolerance).abs() < tolerance * 0.1 {
                break;
            }

            // Adjust k
            if error > tolerance {
                k *= 1.1;
            } else {
                k *= 0.95;
            }
        }

        Ok(k)
    }

    /// Calculate unit cell volume from lattice vectors
    fn calculate_volume(lattice: &Array2<Real>) -> Result<Real> {
        if lattice.shape() != [3, 3] {
            return Err(Error::InvalidInput(format!(
                "Lattice must be 3x3, got {:?}",
                lattice.shape()
            )));
        }

        // Volume = |a₁ · (a₂ × a₃)|
        let a1 = [lattice[[0, 0]], lattice[[1, 0]], lattice[[2, 0]]];
        let a2 = [lattice[[0, 1]], lattice[[1, 1]], lattice[[2, 1]]];
        let a3 = [lattice[[0, 2]], lattice[[1, 2]], lattice[[2, 2]]];

        // a₂ × a₃
        let cross = [
            a2[1] * a3[2] - a2[2] * a3[1],
            a2[2] * a3[0] - a2[0] * a3[2],
            a2[0] * a3[1] - a2[1] * a3[0],
        ];

        // a₁ · (a₂ × a₃)
        let volume = (a1[0] * cross[0] + a1[1] * cross[1] + a1[2] * cross[2]).abs();

        Ok(volume)
    }

    /// Calculate reciprocal lattice vectors
    ///
    /// b₁ = 2π (a₂ × a₃) / V
    /// b₂ = 2π (a₃ × a₁) / V
    /// b₃ = 2π (a₁ × a₂) / V
    fn calculate_reciprocal_lattice(lattice: &Array2<Real>, volume: Real) -> Result<Array2<Real>> {
        let two_pi = 2.0 * std::f64::consts::PI;
        let factor = two_pi / volume;

        let a1 = [lattice[[0, 0]], lattice[[1, 0]], lattice[[2, 0]]];
        let a2 = [lattice[[0, 1]], lattice[[1, 1]], lattice[[2, 1]]];
        let a3 = [lattice[[0, 2]], lattice[[1, 2]], lattice[[2, 2]]];

        // b₁ = 2π (a₂ × a₃) / V
        let b1 = [
            factor * (a2[1] * a3[2] - a2[2] * a3[1]),
            factor * (a2[2] * a3[0] - a2[0] * a3[2]),
            factor * (a2[0] * a3[1] - a2[1] * a3[0]),
        ];

        // b₂ = 2π (a₃ × a₁) / V
        let b2 = [
            factor * (a3[1] * a1[2] - a3[2] * a1[1]),
            factor * (a3[2] * a1[0] - a3[0] * a1[2]),
            factor * (a3[0] * a1[1] - a3[1] * a1[0]),
        ];

        // b₃ = 2π (a₁ × a₂) / V
        let b3 = [
            factor * (a1[1] * a2[2] - a1[2] * a2[1]),
            factor * (a1[2] * a2[0] - a1[0] * a2[2]),
            factor * (a1[0] * a2[1] - a1[1] * a2[0]),
        ];

        let mut recip = Array2::zeros((3, 3));
        for i in 0..3 {
            recip[[i, 0]] = b1[i];
            recip[[i, 1]] = b2[i];
            recip[[i, 2]] = b3[i];
        }

        Ok(recip)
    }

    /// Calculate minimum lattice spacing
    fn min_lattice_spacing(lattice: &Array2<Real>) -> Result<Real> {
        let mut min_norm = Real::MAX;

        for i in 0..3 {
            let norm = (lattice[[0, i]] * lattice[[0, i]]
                + lattice[[1, i]] * lattice[[1, i]]
                + lattice[[2, i]] * lattice[[2, i]])
            .sqrt();
            min_norm = min_norm.min(norm);
        }

        Ok(min_norm)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ewald_new() {
        // Simple cubic lattice
        let lattice =
            Array2::from_shape_vec((3, 3), vec![5.0, 0.0, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 5.0])
                .unwrap();

        let ewald = EwaldSummation::new(&lattice, 1e-6).unwrap();

        // Check that parameters are reasonable
        assert!(ewald.alpha > 0.0);
        assert!(ewald.cutoff_real > 0.0);
        assert!(ewald.cutoff_recip > 0.0);
        assert!((ewald.volume - 125.0).abs() < 1e-10);
    }

    #[test]
    fn compute_forces_is_gated_and_fd_oracle_is_available() {
        let lattice =
            Array2::from_shape_vec((3, 3), vec![8.0, 0.0, 0.0, 0.0, 8.0, 0.0, 0.0, 0.0, 8.0])
                .unwrap();
        let ewald = EwaldSummation::new(&lattice, 1e-6).unwrap();
        let charges = [0.3, -0.3];
        let positions = [Point3::new(0.0, 0.0, 0.0), Point3::new(0.0, 0.0, 2.0)];
        let err = ewald
            .compute_forces::<CoulombTerm>(&charges, &positions)
            .unwrap_err();
        assert!(err.to_string().contains("not implemented analytically"));
        let forces = ewald
            .compute_forces_fd_oracle::<CoulombTerm>(&charges, &positions)
            .unwrap();
        assert!(forces.iter().all(|f| f.norm().is_finite()));
    }

    #[test]
    fn test_coulomb_term() {
        let r = 5.0;
        let alpha = 0.5;

        // Test real-space value
        let real_val = CoulombTerm::real_space_value(r, alpha);
        let a_r = alpha * r;
        let expected = libm::erfc(a_r) / r;
        assert!((real_val - expected).abs() < 1e-10);

        // Test self-energy
        let self_e = CoulombTerm::self_energy(alpha);
        let pi = std::f64::consts::PI;
        let expected_self = -alpha / pi.sqrt();
        assert!((self_e - expected_self).abs() < 1e-10);
    }

    #[test]
    fn test_madelung_nacl() {
        // Test Madelung constant for NaCl
        // This is a simplified test - a full implementation would need
        // proper structure handling

        // Skip this test for now as it requires more infrastructure
        // Will be implemented when full periodic structure support is added
    }
}
