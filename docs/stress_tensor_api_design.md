# Stress Tensor API Design for tblite Rust

**Status:** Ready for Implementation
**Target:** Replace virial approximation with full Fortran-equivalent stress tensor

## Overview

The stress tensor API provides a complete implementation of the `get_hamiltonian_gradient` path from Fortran, including:
- Electronic gradient contribution (from Hamiltonian matrix derivatives)
- Energy-weighted density contribution
- Coulomb interaction stress
- Dispersion stress
- Coordination number derivative chain

## Core Types

### StressTensor

The main result type representing the 3x3 stress tensor.

```rust
/// 3x3 stress tensor (symmetric)
///
/// The stress tensor represents the derivative of energy with respect to
/// strain deformations: sigma_ij = dE/deps_ij
///
/// Reference: tblite/src/tblite/xtb/h0.f90::get_hamiltonian_gradient
#[derive(Debug, Clone, PartialEq)]
pub struct StressTensor {
    /// Storage for 3x3 components in row-major order
    data: [Real; 9],
}

impl StressTensor {
    /// Create a zero stress tensor
    pub fn zero() -> Self;

    /// Create from 3x3 components
    pub fn from_components(data: [[Real; 3]; 3]) -> Self;

    /// Get component (i, j)
    pub fn get(&self, i: usize, j: usize) -> Real;

    /// Set component (i, j)
    pub fn set(&mut self, i: usize, j: usize, value: Real);

    /// Get symmetric component: (sigma_ij + sigma_ji) / 2
    pub fn symmetrize(&mut self);

    /// Add another stress tensor (component-wise)
    pub fn add(&mut self, other: &StressTensor);

    /// Scale by scalar
    pub fn scale(&mut self, factor: Real);

    /// Compute trace (sigma_xx + sigma_yy + sigma_zz)
    pub fn trace(&self) -> Real;

    /// Compute pressure: -trace(sigma) / 3
    pub fn pressure(&self) -> Real;

    /// Get as 3x3 ndarray
    pub fn to_ndarray(&self) -> ndarray::Array2<Real>;
}
```

### StressContributions

A container for the different contributions to the stress tensor, allowing for detailed analysis.

```rust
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
    pub fn zero() -> Self;

    /// Recompute total from individual contributions
    pub fn recompute_total(&mut self);

    /// Get contribution by name
    pub fn get(&self, name: &str) -> Option<&StressTensor>;
}
```

## Builder Types

### StressTensorBuilder

A builder for constructing the stress tensor from individual contributions.

```rust
/// Builder for stress tensor calculation
///
/// This builder accumulates contributions to the stress tensor and
/// constructs the final result.
pub struct StressTensorBuilder {
    /// Accumulated stress tensor
    stress: StressTensor,
    /// Whether to track individual contributions
    track_contributions: bool,
    /// Individual contributions (if tracking enabled)
    contributions: Option<StressContributions>,
}

impl StressTensorBuilder {
    /// Create a new builder
    pub fn new() -> Self;

    /// Enable tracking of individual contributions
    pub fn track_contributions(mut self) -> Self;

    /// Add electronic contribution
    pub fn add_electronic(&mut self, electronic_stress: &StressTensor);

    /// Add Coulomb contribution
    pub fn add_coulomb(&mut self, coulomb_stress: &StressTensor);

    /// Add dispersion contribution
    pub fn add_dispersion(&mut self, dispersion_stress: &StressTensor);

    /// Add repulsion contribution
    pub fn add_repulsion(&mut self, repulsion_stress: &StressTensor);

    /// Add halogen contribution
    pub fn add_halogen(&mut self, halogen_stress: &StressTensor);

    /// Build the final stress tensor
    pub fn build(self) -> StressTensor;

    /// Build with contributions
    pub fn build_with_contributions(self) -> StressContributions;
}
```

## Calculator Types

### StressCalculator

The main calculator trait and implementation for computing stress tensors.

```rust
/// Trait for types that can calculate stress tensors
///
/// Implementors provide the ability to compute stress tensor contributions
/// for different types of interactions.
pub trait StressCalculator {
    /// Calculate stress tensor contribution
    ///
    /// # Arguments
    /// * `mol` - Molecular structure
    /// * `wfn` - Wavefunction
    /// * `cache` - Optional cache for intermediate results
    ///
    /// # Returns
    /// Stress tensor contribution
    fn calculate_stress(
        &self,
        mol: &Structure,
        wfn: &Wavefunction,
        cache: Option<&mut StressCache>,
    ) -> Result<StressTensor>;

    /// Calculate stress and gradient simultaneously
    ///
    /// # Returns
    /// (gradient, stress) tuple
    fn calculate_engrad(
        &self,
        mol: &Structure,
        wfn: &Wavefunction,
        cache: Option<&mut StressCache>,
    ) -> Result<(ndarray::Array2<Real>, StressTensor)>;
}

/// Cache for stress tensor calculations
///
/// Stores intermediate results that can be reused between calculations.
pub struct StressCache {
    /// Cached integrals
    pub integrals: Option<HamiltonianIntegrals>,
    /// Cached potentials
    pub potentials: Option<PotentialCache>,
    /// Cached density matrices
    pub density: Option<DensityCache>,
}

impl StressCache {
    /// Create a new empty cache
    pub fn new() -> Self;

    /// Clear all cached values
    pub fn clear(&mut self);

    /// Check if integrals are cached
    pub fn has_integrals(&self) -> bool;

    /// Get cached integrals (if available)
    pub fn get_integrals(&self) -> Option<&HamiltonianIntegrals>;

    /// Store integrals in cache
    pub fn set_integrals(&mut self, integrals: HamiltonianIntegrals);
}
```

### ElectronicStressCalculator

The main implementation for calculating the electronic contribution to stress.

```rust
/// Calculator for electronic stress tensor contribution
///
/// This calculator implements the full `get_hamiltonian_gradient` path
/// from Fortran, including:
/// - Hamiltonian matrix element gradients
/// - Energy-weighted density contributions
/// - Multipole integral gradients
/// - CN derivative chain contributions
pub struct ElectronicStressCalculator {
    /// Hamiltonian parameters
    h0: CoreHamiltonian,
    /// Basis set
    basis: BasisSet,
    /// Accuracy settings
    accuracy: Real,
}

impl ElectronicStressCalculator {
    /// Create a new calculator
    pub fn new(h0: CoreHamiltonian, basis: BasisSet, accuracy: Real) -> Self;

    /// Calculate stress tensor
    ///
    /// This is the main entry point that follows the Fortran
    /// `get_hamiltonian_gradient` implementation.
    pub fn calculate(
        &self,
        mol: &Structure,
        wfn: &Wavefunction,
        pot: &PotentialType,
        cn: &[Real],
        dcndr: Option<&ndarray::Array3<Real>>,
        dcndL: Option<&ndarray::Array3<Real>>,
    ) -> Result<(ndarray::Array2<Real>, StressTensor)>;

    /// Calculate gradient and stress for a single atom pair
    ///
    /// This is the inner loop of the calculation, following the
    /// Fortran implementation closely.
    fn calculate_pair_contribution(
        &self,
        iat: usize,
        jat: usize,
        vec: &[Real; 3],
        r2: Real,
        mol: &Structure,
        wfn: &Wavefunction,
        pot: &PotentialType,
        cn: &[Real],
    ) -> Result<([Real; 3], Real)>;
}

impl StressCalculator for ElectronicStressCalculator {
    fn calculate_stress(
        &self,
        mol: &Structure,
        wfn: &Wavefunction,
        cache: Option<&mut StressCache>,
    ) -> Result<StressTensor> {
        // Implementation calls self.calculate and extracts stress
    }

    fn calculate_engrad(
        &self,
        mol: &Structure,
        wfn: &Wavefunction,
        cache: Option<&mut StressCache>,
    ) -> Result<(ndarray::Array2<Real>, StressTensor)> {
        self.calculate(mol, wfn, /* other params */)
    }
}
```

## Integration with Existing Code

### Integration with Singlepoint

The stress tensor calculation is integrated into the single-point workflow:

```rust
// In singlepoint.rs::xtb_singlepoint
if grad {
    // Calculate stress from various contributions
    let mut sigma = StressTensor::zero();

    // 1. Hamiltonian gradient contribution (electronic)
    let (gradient, electronic_stress) = electronic_calculator.calculate(
        mol, wfn, pot, cn, dcndr, dcndL
    )?;
    sigma.add(&electronic_stress);

    // 2. Coulomb contribution
    if let Some(coulomb) = &calc.coulomb {
        let coulomb_stress = coulomb.calculate_stress(mol, wfn, None)?;
        sigma.add(&coulomb_stress);
    }

    // 3. Dispersion contribution
    if let Some(dispersion) = &calc.dispersion {
        let dispersion_stress = dispersion.calculate_stress(mol, wfn, None)?;
        sigma.add(&dispersion_stress);
    }

    // 4. CN derivative chain contribution
    if let (Some(dcndr), Some(dcndL)) = (dcndr, dcndL) {
        // Add CN contribution to gradient
        gemv(dcndr, dEdcn, gradient, 1.0);
        // Add CN contribution to stress via dcndL
        gemv(dcndL, dEdcn, &mut sigma, 1.0);
    }

    // Return gradient and stress
    result.gradient = Some(gradient);
    result.stress = Some(sigma);
}
```

## Summary

This API design provides:

1. **Comprehensive Types**: `StressTensor`, `StressContributions`, `StressTensorBuilder`
2. **Calculator Pattern**: `StressCalculator` trait with `ElectronicStressCalculator` implementation
3. **Integration**: Seamless integration with existing `singlepoint.rs` workflow
4. **Flexibility**: Support for tracking individual contributions and building stress tensor incrementally

The implementation follows the Fortran reference closely while providing Rust-idiomatic APIs with proper error handling and type safety.
