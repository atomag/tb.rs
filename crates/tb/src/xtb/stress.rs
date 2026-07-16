//! Stress tensor calculation implementation
//!
//! Reference: tblite/src/tblite/xtb/h0.f90::get_hamiltonian_gradient
//!
//! This module implements the full stress tensor calculation.

use crate::basis::BasisSet;
use crate::xtb::h0::{
    build_hamiltonian_derivative_context_with_cutoff, CoreHamiltonian, HamiltonianGradientResult,
    HamiltonianGradientWorkspace,
};
use crate::xtb::singlepoint::{build_h0_derivative_inputs, FinalDerivativeScratch};
use mctc::env::{Error, Real, Result};
use mctc::io::Structure;
use ndarray::Array2;

/// Convert the internal deformation derivative to the lattice-vector
/// derivative used by the released xTB `$gradlatt` writer.
///
/// The recovered x86 routine `xtb_pbc_tools_mp_sigma_to_latgrad_` evaluates
///
/// `fortran_gradlatt = sigma * transpose(inverse(L))`
///
/// in the mathematical matrix convention shared by the recovered H0 writer.
/// The released `$gradlatt` writer serializes that Fortran column-major output
/// buffer by contiguous three-element groups. The public Rust matrix preserves
/// those printed row groups, so its row-major representation is
///
/// `dE/dL = inverse(L) * transpose(sigma)`.
///
/// This orientation is fixed by the asymmetric NaCoO2 x86 GDB capture at the
/// routine boundary; the cubic NaCl cell alone is symmetry-vacuous here.
///
/// It does not negate, symmetrize, divide by the cell volume, or apply a unit
/// factor. Those operations belong to distinct physical reporting contracts
/// and must not be folded into this conversion.
pub fn sigma_to_lattice_gradient(
    structure: &Structure,
    sigma: &Array2<Real>,
) -> Result<Array2<Real>> {
    if sigma.shape() != [3, 3] {
        return Err(Error::InvalidInput(format!(
            "sigma-to-lattice conversion expects a 3x3 matrix, got {:?}",
            sigma.shape()
        )));
    }
    let lattice = structure.lattice.as_ref().ok_or_else(|| {
        Error::InvalidInput("sigma-to-lattice conversion requires a periodic lattice".to_string())
    })?;
    let inverse = lattice
        .vectors
        .try_inverse()
        .ok_or_else(|| Error::InvalidInput("periodic lattice is singular".to_string()))?;
    let mut lattice_gradient = Array2::zeros((3, 3));
    for row in 0..3 {
        for col in 0..3 {
            for inner in 0..3 {
                lattice_gradient[[row, col]] += inverse[(row, inner)] * sigma[[col, inner]];
            }
        }
    }
    Ok(lattice_gradient)
}

/// 3x3 stress tensor (symmetric)
///
/// The stress tensor represents the derivative of energy with respect to
/// strain deformations: sigma_ij = dE/deps_ij
///
/// The stress tensor is symmetric: sigma_ij = sigma_ji
///
/// Reference: tblite/src/tblite/xtb/h0.f90::get_hamiltonian_gradient
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StressTensor {
    /// Storage for 3x3 components in row-major order
    /// Layout: [s_xx, s_xy, s_xz, s_yx, s_yy, s_yz, s_zx, s_zy, s_zz]
    data: [Real; 9],
}

impl StressTensor {
    /// Create a zero stress tensor
    pub fn zero() -> Self {
        Self { data: [0.0; 9] }
    }

    /// Create from 3x3 components
    ///
    /// # Arguments
    /// * `data` - [[s_xx, s_xy, s_xz], [s_yx, s_yy, s_yz], [s_zx, s_zy, s_zz]]
    pub fn from_components(data: [[Real; 3]; 3]) -> Self {
        Self {
            data: [
                data[0][0], data[0][1], data[0][2], data[1][0], data[1][1], data[1][2], data[2][0],
                data[2][1], data[2][2],
            ],
        }
    }

    /// Create from flat array in row-major order
    ///
    /// # Arguments
    /// * `data` - [s_xx, s_xy, s_xz, s_yx, s_yy, s_yz, s_zx, s_zy, s_zz]
    pub fn from_flat(data: [Real; 9]) -> Self {
        Self { data }
    }

    /// Create from ndarray
    pub fn from_ndarray(array: &ndarray::Array2<Real>) -> Result<Self> {
        if array.shape() != &[3, 3] {
            return Err(Error::InvalidInput(format!(
                "Expected 3x3 array, got {:?}",
                array.shape()
            )));
        }
        let mut data = [0.0; 9];
        for i in 0..3 {
            for j in 0..3 {
                data[i * 3 + j] = array[[i, j]];
            }
        }
        Ok(Self { data })
    }

    /// Get component (i, j)
    ///
    /// # Arguments
    /// * `i` - Row index (0, 1, 2 for x, y, z)
    /// * `j` - Column index (0, 1, 2 for x, y, z)
    pub fn get(&self, i: usize, j: usize) -> Real {
        assert!(i < 3 && j < 3, "Indices must be in range 0..3");
        self.data[i * 3 + j]
    }

    /// Set component (i, j)
    pub fn set(&mut self, i: usize, j: usize, value: Real) {
        assert!(i < 3 && j < 3, "Indices must be in range 0..3");
        self.data[i * 3 + j] = value;
    }

    /// Symmetrize the stress tensor
    ///
    /// Sets sigma_ij = sigma_ji = (sigma_ij + sigma_ji) / 2
    pub fn symmetrize(&mut self) {
        for i in 0..3 {
            for j in (i + 1)..3 {
                let avg = (self.get(i, j) + self.get(j, i)) / 2.0;
                self.set(i, j, avg);
                self.set(j, i, avg);
            }
        }
    }

    /// Add another stress tensor (component-wise)
    pub fn add(&mut self, other: &StressTensor) {
        for i in 0..9 {
            self.data[i] += other.data[i];
        }
    }

    /// Subtract another stress tensor (component-wise)
    pub fn sub(&mut self, other: &StressTensor) {
        for i in 0..9 {
            self.data[i] -= other.data[i];
        }
    }

    /// Scale by scalar
    pub fn scale(&mut self, factor: Real) {
        for i in 0..9 {
            self.data[i] *= factor;
        }
    }

    /// Compute trace (sigma_xx + sigma_yy + sigma_zz)
    pub fn trace(&self) -> Real {
        self.get(0, 0) + self.get(1, 1) + self.get(2, 2)
    }

    /// Compute pressure: -trace(sigma) / 3
    pub fn pressure(&self) -> Real {
        -self.trace() / 3.0
    }

    /// Get diagonal components [s_xx, s_yy, s_zz]
    pub fn diagonal(&self) -> [Real; 3] {
        [self.get(0, 0), self.get(1, 1), self.get(2, 2)]
    }

    /// Get off-diagonal components [s_xy, s_xz, s_yz]
    pub fn off_diagonal(&self) -> [Real; 3] {
        [self.get(0, 1), self.get(0, 2), self.get(1, 2)]
    }

    /// Get Frobenius norm
    pub fn frobenius_norm(&self) -> Real {
        self.data.iter().map(|x| x * x).sum::<Real>().sqrt()
    }

    /// Get maximum absolute value
    pub fn max_abs(&self) -> Real {
        self.data.iter().map(|x| x.abs()).fold(0.0, f64::max)
    }

    /// Convert to 3x3 ndarray
    pub fn to_ndarray(&self) -> ndarray::Array2<Real> {
        ndarray::Array2::from_shape_vec((3, 3), self.data.to_vec()).expect("Valid 3x3 array")
    }
}

impl Default for StressTensor {
    fn default() -> Self {
        Self::zero()
    }
}

impl std::ops::Add for StressTensor {
    type Output = Self;

    fn add(mut self, other: Self) -> Self {
        for i in 0..9 {
            self.data[i] += other.data[i];
        }
        self
    }
}

impl std::ops::AddAssign for StressTensor {
    fn add_assign(&mut self, other: Self) {
        for i in 0..9 {
            self.data[i] += other.data[i];
        }
    }
}

impl std::ops::Sub for StressTensor {
    type Output = Self;

    fn sub(mut self, other: Self) -> Self {
        for i in 0..9 {
            self.data[i] -= other.data[i];
        }
        self
    }
}

impl std::ops::SubAssign for StressTensor {
    fn sub_assign(&mut self, other: Self) {
        for i in 0..9 {
            self.data[i] -= other.data[i];
        }
    }
}

impl std::ops::Mul<Real> for StressTensor {
    type Output = Self;

    fn mul(mut self, scalar: Real) -> Self {
        self.scale(scalar);
        self
    }
}

impl std::ops::Mul<StressTensor> for Real {
    type Output = StressTensor;

    fn mul(self, mut tensor: StressTensor) -> StressTensor {
        tensor.scale(self);
        tensor
    }
}

impl std::ops::MulAssign<Real> for StressTensor {
    fn mul_assign(&mut self, scalar: Real) {
        self.scale(scalar);
    }
}

impl std::ops::Div<Real> for StressTensor {
    type Output = Self;

    fn div(mut self, scalar: Real) -> Self {
        self.scale(1.0 / scalar);
        self
    }
}

impl std::ops::DivAssign<Real> for StressTensor {
    fn div_assign(&mut self, scalar: Real) {
        self.scale(1.0 / scalar);
    }
}

impl std::fmt::Display for StressTensor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        writeln!(f, "Stress Tensor (Hartree/bohr^3):")?;
        writeln!(
            f,
            "  [{:12.6}, {:12.6}, {:12.6}]",
            self.get(0, 0),
            self.get(0, 1),
            self.get(0, 2)
        )?;
        writeln!(
            f,
            "  [{:12.6}, {:12.6}, {:12.6}]",
            self.get(1, 0),
            self.get(1, 1),
            self.get(1, 2)
        )?;
        writeln!(
            f,
            "  [{:12.6}, {:12.6}, {:12.6}]",
            self.get(2, 0),
            self.get(2, 1),
            self.get(2, 2)
        )?;
        writeln!(f, "  Trace: {:12.6}", self.trace())?;
        writeln!(f, "  Pressure: {:12.6}", self.pressure())
    }
}

/// Calculator for electronic stress tensor contribution
///
/// This calculator implements the full `get_hamiltonian_gradient path
/// from Fortran, using the CoreHamiltonian::get_hamiltonian_gradient method.
pub struct ElectronicStressCalculator {
    /// Hamiltonian parameters
    h0: CoreHamiltonian,
    /// Basis set
    basis: BasisSet,
}

impl ElectronicStressCalculator {
    /// Create a new calculator
    pub fn new(h0: CoreHamiltonian, basis: BasisSet) -> Self {
        Self { h0, basis }
    }

    /// Calculate electronic gradient and stress tensor
    ///
    /// This is the main entry point that uses CoreHamiltonian::get_hamiltonian_gradient.
    pub fn calculate(
        &self,
        mol: &Structure,
        wfn: &crate::wavefunction::Wavefunction,
        pot: &crate::scf::potential::Potential,
    ) -> Result<HamiltonianGradientResult> {
        let shell_selfenergy = vec![0.0; self.basis.nsh];
        let dsedcn = vec![0.0; self.basis.nsh];
        let context = build_hamiltonian_derivative_context_with_cutoff(
            mol,
            &self.basis,
            self.basis.realspace_cutoff(None),
        )?;
        let mut scratch = FinalDerivativeScratch::default();
        let h0_inputs = build_h0_derivative_inputs(
            &self.basis,
            wfn,
            crate::xtb::singlepoint::H0FinalPotentialRef::Owned(pot),
            &mut scratch,
        );
        let mut workspace = HamiltonianGradientWorkspace::default();
        self.h0.get_hamiltonian_gradient(
            mol,
            &context,
            &self.basis,
            &h0_inputs.spin_inputs,
            &h0_inputs.potential,
            &shell_selfenergy,
            &dsedcn,
            &mut workspace,
        )
    }
}

/// Container for stress tensor contributions
///
/// This structure holds the individual contributions to the total stress tensor,
/// allowing for detailed analysis and debugging.
#[derive(Debug, Clone, PartialEq)]
pub struct StressContributions {
    /// Electronic contribution from Hamiltonian gradient
    pub electronic: StressTensor,
    /// Coulomb interaction stress
    pub coulomb: StressTensor,
    /// Dispersion stress (D4)
    pub dispersion: StressTensor,
    /// Repulsion stress
    pub repulsion: StressTensor,
    /// Halogen bonding stress
    pub halogen: Option<StressTensor>,
    /// Total stress tensor (sum of all contributions)
    pub total: StressTensor,
}

impl StressContributions {
    /// Create empty contributions container
    pub fn zero() -> Self {
        Self {
            electronic: StressTensor::zero(),
            coulomb: StressTensor::zero(),
            dispersion: StressTensor::zero(),
            repulsion: StressTensor::zero(),
            halogen: None,
            total: StressTensor::zero(),
        }
    }

    /// Recompute total from individual contributions
    pub fn recompute_total(&mut self) {
        self.total = StressTensor::zero();
        self.total.add(&self.electronic);
        self.total.add(&self.coulomb);
        self.total.add(&self.dispersion);
        self.total.add(&self.repulsion);
        if let Some(ref halogen) = self.halogen {
            self.total.add(halogen);
        }
    }

    /// Get contribution by name
    pub fn get(&self, name: &str) -> Option<&StressTensor> {
        match name {
            "electronic" => Some(&self.electronic),
            "coulomb" => Some(&self.coulomb),
            "dispersion" => Some(&self.dispersion),
            "repulsion" => Some(&self.repulsion),
            "halogen" => self.halogen.as_ref(),
            "total" => Some(&self.total),
            _ => None,
        }
    }

    /// Get contribution by name (mutable)
    pub fn get_mut(&mut self, name: &str) -> Option<&mut StressTensor> {
        match name {
            "electronic" => Some(&mut self.electronic),
            "coulomb" => Some(&mut self.coulomb),
            "dispersion" => Some(&mut self.dispersion),
            "repulsion" => Some(&mut self.repulsion),
            "halogen" => self.halogen.as_mut(),
            "total" => Some(&mut self.total),
            _ => None,
        }
    }
}

impl Default for StressContributions {
    fn default() -> Self {
        Self::zero()
    }
}

impl std::fmt::Display for StressContributions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        writeln!(f, "Stress Tensor Contributions (Hartree/bohr^3):")?;
        writeln!(
            f,
            "  Electronic:  trace={:12.6}, pressure={:12.6}",
            self.electronic.trace(),
            self.electronic.pressure()
        )?;
        writeln!(
            f,
            "  Coulomb:     trace={:12.6}, pressure={:12.6}",
            self.coulomb.trace(),
            self.coulomb.pressure()
        )?;
        writeln!(
            f,
            "  Dispersion:  trace={:12.6}, pressure={:12.6}",
            self.dispersion.trace(),
            self.dispersion.pressure()
        )?;
        writeln!(
            f,
            "  Repulsion:   trace={:12.6}, pressure={:12.6}",
            self.repulsion.trace(),
            self.repulsion.pressure()
        )?;
        if let Some(ref halogen) = self.halogen {
            writeln!(
                f,
                "  Halogen:     trace={:12.6}, pressure={:12.6}",
                halogen.trace(),
                halogen.pressure()
            )?;
        }
        writeln!(
            f,
            "  Total:       trace={:12.6}, pressure={:12.6}",
            self.total.trace(),
            self.total.pressure()
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_stress_tensor_zero() {
        let stress = StressTensor::zero();
        assert_eq!(stress.trace(), 0.0);
        assert_eq!(stress.pressure(), 0.0);
        for i in 0..3 {
            for j in 0..3 {
                assert_eq!(stress.get(i, j), 0.0);
            }
        }
    }

    #[test]
    fn test_stress_tensor_components() {
        let stress =
            StressTensor::from_components([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]);
        assert_eq!(stress.get(0, 0), 1.0);
        assert_eq!(stress.get(0, 1), 2.0);
        assert_eq!(stress.get(1, 0), 4.0);
        assert_eq!(stress.get(2, 2), 9.0);
    }

    #[test]
    fn test_stress_tensor_trace() {
        let stress =
            StressTensor::from_components([[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0]]);
        assert_eq!(stress.trace(), 6.0);
    }

    #[test]
    fn test_stress_tensor_pressure() {
        let stress =
            StressTensor::from_components([[3.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 3.0]]);
        // Pressure = -trace/3 = -9/3 = -3
        assert_eq!(stress.pressure(), -3.0);
    }

    #[test]
    fn test_stress_tensor_add() {
        let mut stress1 =
            StressTensor::from_components([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]);
        let stress2 =
            StressTensor::from_components([[0.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 0.0]]);
        stress1.add(&stress2);
        assert_eq!(stress1.get(0, 0), 1.0);
        assert_eq!(stress1.get(1, 1), 2.0);
    }

    #[test]
    fn test_stress_tensor_scale() {
        let mut stress =
            StressTensor::from_components([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]);
        stress.scale(2.0);
        assert_eq!(stress.get(0, 0), 2.0);
        assert_eq!(stress.get(1, 1), 10.0);
        assert_eq!(stress.get(2, 2), 18.0);
    }

    #[test]
    fn test_stress_tensor_symmetrize() {
        let mut stress =
            StressTensor::from_components([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]);
        stress.symmetrize();
        // After symmetrization, s_xy = s_yx = (2+4)/2 = 3
        assert_eq!(stress.get(0, 1), 3.0);
        assert_eq!(stress.get(1, 0), 3.0);
        // s_xz = s_zx = (3+7)/2 = 5
        assert_eq!(stress.get(0, 2), 5.0);
        assert_eq!(stress.get(2, 0), 5.0);
        // s_yz = s_zy = (6+8)/2 = 7
        assert_eq!(stress.get(1, 2), 7.0);
        assert_eq!(stress.get(2, 1), 7.0);
    }

    #[test]
    fn test_stress_contributions() {
        let mut contributions = StressContributions::zero();
        contributions.electronic =
            StressTensor::from_components([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]);
        contributions.coulomb =
            StressTensor::from_components([[0.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 0.0]]);
        contributions.recompute_total();
        assert_eq!(contributions.total.get(0, 0), 1.0);
        assert_eq!(contributions.total.get(1, 1), 2.0);
    }

    #[test]
    fn test_stress_tensor_arithmetic() {
        let s1 = StressTensor::from_components([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]);
        let s2 = StressTensor::from_components([[0.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 0.0]]);

        // Addition
        let s3 = s1 + s2;
        assert_eq!(s3.get(0, 0), 1.0);
        assert_eq!(s3.get(1, 1), 2.0);

        // Scalar multiplication
        let s4 = s1 * 2.0;
        assert_eq!(s4.get(0, 0), 2.0);

        // Division
        let s5 = s4 / 2.0;
        assert_eq!(s5.get(0, 0), 1.0);
    }
}
