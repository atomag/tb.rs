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

    /// Model-specific pre-square-root factor used to extrapolate C8 from C6.
    fn c8_extrapolation_factor(&self, element_idx: usize) -> Real;

    /// Maximum number of reference systems.
    fn max_reference_count(&self) -> usize;

    /// Number of reference systems for a species index.
    fn reference_count(&self, element_idx: usize) -> usize;

    /// Reference C6 coefficient for species/reference indices.
    fn reference_c6(&self, isp: usize, jsp: usize, iref: usize, jref: usize) -> Real;

    /// Flat contiguous `mref x mref` row-major reference C6 block for species pair `(isp, jsp)`.
    fn c6_block(&self, isp: usize, jsp: usize) -> &[Real];

    /// Reference coordination number for species `isp` and reference `iref`.
    fn ref_cn(&self, isp: usize, iref: usize) -> Real;

    /// Reference partial charge for species `isp` and reference `iref`.
    fn ref_q(&self, isp: usize, iref: usize) -> Real;

    /// Gaussian multiplicity for species `isp` and reference `iref`.
    fn ref_ngw(&self, isp: usize, iref: usize) -> usize;

    /// Pairwise CN-interpolation weighting factor for species pair `(isp, jsp)`.
    fn ref_wf(&self, isp: usize, jsp: usize) -> Real;

    /// Reference dynamic polarizability for one frequency, reference, and species.
    fn reference_polarizability(
        &self,
        frequency_idx: usize,
        reference_idx: usize,
        element_idx: usize,
    ) -> Real;

    /// Generate weights for all reference systems.
    fn fill_reference_weights(
        &self,
        structure: &Structure,
        cn: &[Real],
        q: &[Real],
        gwvec: &mut Array3<Real>,
        gwdcn: Option<&mut Array3<Real>>,
        gwdq: Option<&mut Array3<Real>>,
    );

    /// Calculate atomic C6 coefficients from reference weights.
    fn fill_atomic_c6(
        &self,
        structure: &Structure,
        gwvec: &Array3<Real>,
        gwdcn: Option<&Array3<Real>>,
        gwdq: Option<&Array3<Real>>,
        c6: &mut Array2<Real>,
        dc6dcn: Option<&mut Array2<Real>>,
        dc6dq: Option<&mut Array2<Real>>,
    );

    /// Calculate atomic static polarizabilities from reference weights.
    fn polarizabilities(
        &self,
        structure: &Structure,
        coordination_numbers: &[Real],
        charges: &[Real],
    ) -> Vec<Real> {
        let nat = structure.natoms;
        let ncoup = self.ncoup();
        assert!(
            ncoup == 1 || ncoup == nat,
            "D4 reference weights require one global coupling slot or one slot per atom"
        );
        let mut weights = Array3::zeros((self.max_reference_count(), nat, ncoup));
        self.fill_reference_weights(
            structure,
            coordination_numbers,
            charges,
            &mut weights,
            None,
            None,
        );

        let element_indices = self.element_indices(structure);
        let mut polarizabilities = vec![0.0; nat];
        for atom in 0..nat {
            let element = element_indices[atom];
            let coupling = if ncoup == 1 { 0 } else { atom };
            for reference in 0..self.reference_count(element) {
                polarizabilities[atom] += weights[[reference, atom, coupling]]
                    * self.reference_polarizability(0, reference, element);
            }
        }
        polarizabilities
    }

    /// Calculate the molecular atom-pair C6 coefficient matrix.
    fn c6_coefficients(
        &self,
        structure: &Structure,
        coordination_numbers: &[Real],
        charges: &[Real],
    ) -> Vec<Vec<Real>> {
        let nat = structure.natoms;
        let ncoup = self.ncoup();
        assert!(
            ncoup == 1 || ncoup == nat,
            "D4 reference weights require one global coupling slot or one slot per atom"
        );
        let mut weights = Array3::zeros((self.max_reference_count(), nat, ncoup));
        self.fill_reference_weights(
            structure,
            coordination_numbers,
            charges,
            &mut weights,
            None,
            None,
        );
        let mut coefficients = Array2::zeros((nat, nat));
        self.fill_atomic_c6(
            structure,
            &weights,
            None,
            None,
            &mut coefficients,
            None,
            None,
        );
        coefficients
            .rows()
            .into_iter()
            .map(|row| row.to_vec())
            .collect()
    }

    /// Calculate C8 coefficients using the model-specific extrapolation factor.
    fn c8_coefficients(
        &self,
        structure: &Structure,
        coordination_numbers: &[Real],
        charges: &[Real],
    ) -> Vec<Vec<Real>> {
        let c6 = self.c6_coefficients(structure, coordination_numbers, charges);
        extrapolate_c8(self, structure, &c6)
    }
}

/// Extrapolate an already computed C6 matrix with the unchanged model-specific rule.
pub(crate) fn extrapolate_c8<M: DispersionModel + ?Sized>(
    model: &M,
    structure: &Structure,
    c6: &[Vec<Real>],
) -> Vec<Vec<Real>> {
    let element_indices = model.element_indices(structure);
    let nat = structure.natoms;
    let mut c8 = vec![vec![0.0; nat]; nat];
    for atom_i in 0..nat {
        let factor_i = model.c8_extrapolation_factor(element_indices[atom_i]);
        for atom_j in 0..nat {
            let factor_j = model.c8_extrapolation_factor(element_indices[atom_j]);
            let pair_factor = (factor_i * factor_j).sqrt();
            c8[atom_i][atom_j] = 3.0 * c6[atom_i][atom_j] * pair_factor;
        }
    }
    c8
}
