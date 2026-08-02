//! Common dispersion model interface.

use mctc::env::Real;
use mctc::io::Structure;
use ndarray::{Array2, Array3};

/// Shared interface for D4-style reference-weight models.
pub trait DispersionModel {
    /// Number of coupled atom slots in the weight vectors.
    fn ncoup(&self) -> usize;

    /// Unique element atomic numbers in first-appearance order.
    fn unique_vec(&self) -> &[u8];

    /// Map every atom to the model's unique-element table.
    fn element_indices(&self, structure: &Structure) -> Vec<usize> {
        let unique = self.unique_vec();
        structure
            .elements
            .iter()
            .map(|element| {
                unique
                    .iter()
                    .position(|&atomic_number| atomic_number == element.atomic_number())
                    .unwrap_or_else(|| {
                        panic!(
                            "D4 model has no species entry for atomic number {}",
                            element.atomic_number()
                        )
                    })
            })
            .collect()
    }

    /// Covalent radii for coordination number.
    fn rcov(&self) -> &[Real];

    /// Electronegativity values for coordination number.
    fn en(&self) -> &[Real];

    /// Effective C8 extrapolation moments.
    fn r4r2(&self) -> &[Real];

    /// Maximum number of reference systems.
    fn get_max_ref(&self) -> usize;

    /// Number of reference systems for a species index.
    fn get_ref_count(&self, element_idx: usize) -> usize;

    /// Reference C6 coefficient for species/reference indices.
    fn get_c6_ref(&self, isp: usize, jsp: usize, iref: usize, jref: usize) -> Real;

    /// Generate weights for all reference systems.
    fn weight_references(
        &self,
        structure: &Structure,
        cn: &[Real],
        q: &[Real],
        gwvec: &mut Array3<Real>,
        gwdcn: Option<&mut Array3<Real>>,
        gwdq: Option<&mut Array3<Real>>,
    );

    /// Calculate atomic C6 coefficients from reference weights.
    fn get_atomic_c6(
        &self,
        structure: &Structure,
        gwvec: &Array3<Real>,
        gwdcn: Option<&Array3<Real>>,
        gwdq: Option<&Array3<Real>>,
        c6: &mut Array2<Real>,
        dc6dcn: Option<&mut Array2<Real>>,
        dc6dq: Option<&mut Array2<Real>>,
    );
}
