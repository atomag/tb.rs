//! # CM5 (Charge Model 5) Correction
//!
//! CM5 corrects atomic charges to better represent electrostatic potential
//! and improve solvation energy predictions. It builds upon Hirshfeld charges
//! with element-specific and bond-type corrections.
//!
//! ## Theory
//!
//! CM5 charges are obtained by adding pair-wise corrections to reference charges:
//!
//! ```text
//! Q_CM5,i = Q_ref,i + ΔQ_CM5,i
//! ```
//!
//! where ΔQ_CM5,i is a sum over pairwise interactions:
//!
//! ```text
//! ΔQ_CM5,i = Σ_j B_ij * exp(-α (r_ij - R_i - R_j))
//! ```
//!
//! with B_ij from the CM5 parameter set and α = 2.4740 Å⁻¹.
//!
//! ## Reference
//!
//! See: J. Chem. Theory Comput. 2012, 8, 2, 527–541
//! <https://doi.org/10.1021/ct200866d>
//!
//! Reference: tblite/src/tblite/solvation/cm5.f90

use mctc::data::atomic_radius;
use mctc::env::{Real, Result};
use mctc::io::Structure;
use ndarray::{Array1, Array2, Array3};

use super::{SolvationState, Solvent};

/// Maximum number of elements supported in CM5 parameter set
const MAX_ELEMENTS: usize = 118;

/// CM5 alpha parameter (2.4740 Å⁻¹ converted to atomic units).
const CM5_ALPHA: Real = 2.4740 / 1.889_726_124_620_440_4;

/// CM5 model atomic parameters
///
/// Values from the original CM5 publication and tblite implementation
const CM5_A0: [Real; MAX_ELEMENTS] = [
    0.0056, -0.1543, 0.0000, 0.0333, -0.1030, -0.0446, -0.1072, -0.0802, -0.0629, -0.1088, 0.0184,
    0.0000, -0.0726, -0.0790, -0.0756, -0.0565, -0.0444, -0.0767, 0.0130, 0.0000, 0.0000, 0.0000,
    0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, -0.0512, -0.0557, -0.0533,
    -0.0399, -0.0313, -0.0541, 0.0092, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000,
    0.0000, 0.0000, -0.0361, -0.0393, -0.0376, -0.0281, -0.0220, -0.0381, 0.0065, 0.0000, 0.0000,
    0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000,
    0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000,
    0.0000, -0.0255, -0.0277, -0.0265, -0.0198, -0.0155, -0.0269, 0.0046, 0.0000, 0.0000, 0.0000,
    0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000,
    0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, -0.0179,
    -0.0195, -0.0187, -0.0140, -0.0110, -0.0189,
];

/// CM5 parameters struct for API compatibility
#[derive(Debug, Clone)]
pub struct Cm5Parameters {
    /// Solvent properties
    pub solvent: Solvent,
    /// Atomic parameters for CM5 correction (d_H values)
    pub atomic_params: Array1<Real>,
    /// Whether to use Hirshfeld charges as reference
    pub use_hirshfeld: bool,
    /// Whether to apply CM5 correction
    pub use_cm5: bool,
    /// Scaling factor for Hirshfeld charges
    pub hirshfeld_scale: Real,
}

impl Cm5Parameters {
    /// Create new CM5 parameters
    pub fn new(solvent: Solvent, natoms: usize) -> Self {
        Self {
            solvent,
            atomic_params: Array1::zeros(natoms),
            use_hirshfeld: true,
            use_cm5: true,
            hirshfeld_scale: 1.0,
        }
    }

    /// Set whether to use Hirshfeld charges
    pub fn with_hirshfeld(mut self, use_hirshfeld: bool) -> Self {
        self.use_hirshfeld = use_hirshfeld;
        self
    }

    /// Set whether to apply CM5 correction
    pub fn with_cm5(mut self, use_cm5: bool) -> Self {
        self.use_cm5 = use_cm5;
        self
    }

    /// Set Hirshfeld scaling factor
    pub fn with_hirshfeld_scale(mut self, scale: Real) -> Self {
        self.hirshfeld_scale = scale;
        self
    }
}

/// CM5 charge correction
#[derive(Debug, Clone)]
pub struct Cm5Correction {
    /// Parameters for backwards compatibility
    pub parameters: Cm5Parameters,
    /// Pairwise parameters for CM5 correction
    pair_params: [[Real; MAX_ELEMENTS]; MAX_ELEMENTS],
}

impl Cm5Correction {
    /// Create new CM5 correction (backwards-compatible API)
    pub fn new(solvent: Solvent, natoms: usize) -> Self {
        let mut pair_params = [[0.0; MAX_ELEMENTS]; MAX_ELEMENTS];

        // Set up pair parameters from CM5_A0
        for i in 0..MAX_ELEMENTS {
            for j in (i + 1)..MAX_ELEMENTS {
                pair_params[i][j] = CM5_A0[i] - CM5_A0[j];
            }
        }

        // Special overrides for specific bonds (from Fortran code)
        pair_params[0][5] = 0.0502; // H-C (1-6)
        pair_params[0][6] = 0.1747; // H-N (1-7)
        pair_params[0][7] = 0.1671; // H-O (1-8)
        pair_params[5][6] = 0.0556; // C-N (6-7)
        pair_params[5][7] = 0.0234; // C-O (6-8)
        pair_params[6][7] = -0.0346; // N-O (7-8)

        // Fill in the symmetric part with opposite sign
        for i in 0..MAX_ELEMENTS {
            for j in (i + 1)..MAX_ELEMENTS {
                pair_params[j][i] = -pair_params[i][j];
            }
        }

        Self {
            parameters: Cm5Parameters::new(solvent, natoms),
            pair_params,
        }
    }

    /// Get CM5 charges and their derivatives
    ///
    /// # Arguments
    /// * `structure` - Molecular structure
    ///
    /// # Returns
    /// Tuple of (CM5 charges, CM5 charge derivatives)
    pub fn get_cm5_charges(&self, structure: &Structure) -> (Array1<Real>, Array3<Real>) {
        let natoms = structure.natoms;
        if !self.parameters.use_cm5 {
            return (Array1::zeros(natoms), Array3::zeros((3, natoms, natoms)));
        }

        let mut cm5 = Array1::zeros(natoms);
        let mut dcm5dr = Array3::zeros((3, natoms, natoms));

        let elements = &structure.elements;
        let positions = &structure.positions;

        for i in 0..natoms {
            let z_i = elements[i].atomic_number() as usize;
            let rad_i = atomic_radius(z_i);

            for j in 0..i {
                let z_j = elements[j].atomic_number() as usize;
                if z_i == z_j {
                    continue;
                }

                let rad_j = atomic_radius(z_j);

                // Get pair parameters
                let p_ij = if z_i <= MAX_ELEMENTS && z_j <= MAX_ELEMENTS {
                    self.pair_params[z_i - 1][z_j - 1]
                } else {
                    0.0
                };
                let p_ji = if z_i <= MAX_ELEMENTS && z_j <= MAX_ELEMENTS {
                    self.pair_params[z_j - 1][z_i - 1]
                } else {
                    0.0
                };

                // Calculate distance
                let dx = positions[i].x - positions[j].x;
                let dy = positions[i].y - positions[j].y;
                let dz = positions[i].z - positions[j].z;
                let dist = (dx * dx + dy * dy + dz * dz).sqrt();

                if dist < 1e-10 {
                    continue;
                }

                // Calculate exponential term
                let arg = CM5_ALPHA * (dist - rad_i - rad_j);
                let bkk = (-arg).exp();
                let bkkda = bkk * CM5_ALPHA / dist;

                // Add to CM5 charges
                cm5[i] += bkk * p_ij;
                cm5[j] += bkk * p_ji;

                // Calculate derivatives
                let term_ij = bkkda * p_ij;
                let term_ji = bkkda * p_ji;

                // dcm5dr(:, i, i) -= term * rab
                dcm5dr[[0, i, i]] -= term_ij * dx;
                dcm5dr[[1, i, i]] -= term_ij * dy;
                dcm5dr[[2, i, i]] -= term_ij * dz;

                // dcm5dr(:, j, j) += term_ji * rab
                dcm5dr[[0, j, j]] += term_ji * dx;
                dcm5dr[[1, j, j]] += term_ji * dy;
                dcm5dr[[2, j, j]] += term_ji * dz;

                // dcm5dr(:, i, j) -= term_ji * rab
                dcm5dr[[0, i, j]] -= term_ji * dx;
                dcm5dr[[1, i, j]] -= term_ji * dy;
                dcm5dr[[2, i, j]] -= term_ji * dz;

                // dcm5dr(:, j, i) += term_ij * rab
                dcm5dr[[0, j, i]] += term_ij * dx;
                dcm5dr[[1, j, i]] += term_ij * dy;
                dcm5dr[[2, j, i]] += term_ij * dz;
            }
        }

        (cm5, dcm5dr)
    }

    /// Calculate CM5 charge correction
    pub fn calculate(
        &self,
        structure: &Structure,
        _charges: &Array1<Real>,
        state: &mut SolvationState,
    ) -> Result<()> {
        let (cm5_charges, _) = self.get_cm5_charges(structure);
        state.cm5_charges = cm5_charges;
        state.energy_cm5 = 0.0;
        Ok(())
    }

    /// Calculate gradient of CM5 correction
    pub fn gradient(
        &self,
        structure: &Structure,
        _charges: &Array1<Real>,
        _charge_derivs: Option<&Array2<Real>>,
    ) -> Result<Array2<Real>> {
        let (_, dcm5dr) = self.get_cm5_charges(structure);

        // Convert from (3, nat, nat) to (nat, 3) by summing over last dimension
        let natoms = structure.natoms;
        let mut grad = Array2::zeros((natoms, 3));
        for i in 0..natoms {
            for j in 0..natoms {
                grad[[i, 0]] += dcm5dr[[0, i, j]];
                grad[[i, 1]] += dcm5dr[[1, i, j]];
                grad[[i, 2]] += dcm5dr[[2, i, j]];
            }
        }

        Ok(grad)
    }
}

impl Default for Cm5Correction {
    fn default() -> Self {
        Self::new(Solvent::water(), 0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::solvation::data::Solvent;
    use mctc::io::Element;
    use nalgebra::Point3;

    #[test]
    fn test_cm5_alpha_matches_fortran_conversion() {
        assert!((CM5_ALPHA - 2.4740 / 1.889_726_124_620_440_4).abs() < 1.0e-15);
    }

    #[test]
    fn test_cm5_creation() {
        let cm5 = Cm5Correction::new(Solvent::water(), 3);
        assert!((cm5.pair_params[0][5] - 0.0502).abs() < 1e-10);
        assert!((cm5.pair_params[5][0] + 0.0502).abs() < 1e-10);
    }

    #[test]
    fn test_cm5_water() {
        let cm5 = Cm5Correction::new(Solvent::water(), 3);

        let elements = vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen];
        let positions = vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.96 / 0.529177210903, 0.0, 0.0),
            Point3::new(-0.24 / 0.529177210903, 0.93 / 0.529177210903, 0.0),
        ];
        let structure = Structure::new(elements, positions).unwrap();

        let (cm5_charges, dcm5dr) = cm5.get_cm5_charges(&structure);

        assert!(cm5_charges.iter().any(|&q| q.abs() > 1e-10));
        assert_eq!(dcm5dr.shape(), &[3, 3, 3]);
    }

    #[test]
    fn test_cm5_charge_conservation() {
        let cm5 = Cm5Correction::new(Solvent::water(), 3);

        let elements = vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen];
        let positions = vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.96 / 0.529177210903, 0.0, 0.0),
            Point3::new(-0.24 / 0.529177210903, 0.93 / 0.529177210903, 0.0),
        ];
        let structure = Structure::new(elements, positions).unwrap();

        let (cm5_charges, dcm5dr) = cm5.get_cm5_charges(&structure);
        assert!(cm5_charges.sum().abs() < 1.0e-12);

        for axis in 0..3 {
            for atom in 0..structure.natoms {
                let mut derivative_sum = 0.0;
                for target in 0..structure.natoms {
                    derivative_sum += dcm5dr[[axis, atom, target]];
                }
                assert!(
                    derivative_sum.abs() < 1.0e-12,
                    "CM5 derivative should conserve total charge for axis {axis}, atom {atom}: {derivative_sum}"
                );
            }
        }
    }

    #[test]
    fn test_cm5_disable_flag_returns_zero_correction() {
        let mut cm5 = Cm5Correction::new(Solvent::water(), 2);
        cm5.parameters.use_cm5 = false;

        let elements = vec![Element::Hydrogen, Element::Oxygen];
        let positions = vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.8, 0.0, 0.0)];
        let structure = Structure::new(elements, positions).unwrap();

        let (cm5_charges, dcm5dr) = cm5.get_cm5_charges(&structure);
        assert!(cm5_charges.iter().all(|charge| charge.abs() < 1.0e-14));
        assert!(dcm5dr.iter().all(|value| value.abs() < 1.0e-14));
    }

    #[test]
    fn test_cm5_a0_heavy_elements() {
        // Verify the heavy element parameters are correct
        assert!((CM5_A0[112] - (-0.0179)).abs() < 1e-10);
        assert!((CM5_A0[113] - (-0.0195)).abs() < 1e-10);
        assert!((CM5_A0[114] - (-0.0187)).abs() < 1e-10);
        assert!((CM5_A0[115] - (-0.0140)).abs() < 1e-10);
        assert!((CM5_A0[116] - (-0.0110)).abs() < 1e-10);
        assert!((CM5_A0[117] - (-0.0189)).abs() < 1e-10);
    }
}
