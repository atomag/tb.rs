// SPDX-License-Identifier: LGPL-3.0-or-later
//! Shared construction kernels for D4-family reference models.

use mctc::env::Real;

use super::d4::TRAPZD_WEIGHTS;

const N_FREQUENCIES: usize = 23;

/// Convert the immutable tables before arithmetic. The model ABI stores Real.
pub(super) trait ReferenceFloat: nalgebra::RealField + Copy + From<u8> + Into<Real> {
    fn load(x: Real) -> Self;
    fn index(self) -> usize;
}

impl ReferenceFloat for f32 {
    fn load(x: Real) -> Self {
        x as f32
    }

    fn index(self) -> usize {
        self as usize
    }
}

impl ReferenceFloat for Real {
    fn load(x: Real) -> Self {
        x
    }

    fn index(self) -> usize {
        self as usize
    }
}

/// Build reference C6 coefficients from imaginary-frequency polarizabilities.
///
/// `aiw` uses flat contiguous `[(species * mref + reference) * 23 + frequency]`
/// indexing and `ref_count` gives the active reference count for each species.
/// The returned flat buffer has length `nsp * nsp * mref * mref` with indexing
/// `((species_i * nsp + species_j) * mref + reference_i) * mref + reference_j`.
///
/// Symmetry-equivalent species/reference pairs are integrated once and copied
/// to the reciprocal slot.
pub fn precompute_reference_c6(aiw: &[Real], ref_count: &[usize], mref: usize) -> Vec<Real> {
    reference_c6(aiw, ref_count, mref)
}

pub(super) fn reference_c6<T: ReferenceFloat>(
    aiw: &[T],
    ref_count: &[usize],
    mref: usize,
) -> Vec<Real> {
    let species_count = ref_count.len();
    assert_eq!(
        aiw.len(),
        species_count * mref * N_FREQUENCIES,
        "D4 flat polarizability table has inconsistent length"
    );
    for (species, &count) in ref_count.iter().enumerate() {
        assert!(
            count <= mref,
            "D4 species {species} has {count} active references, exceeding {mref}"
        );
    }

    let block_stride = mref * mref;
    let mut c6 = vec![0.0; species_count * species_count * block_stride];
    let prefactor = T::load(3.0) / T::pi();
    let weights = TRAPZD_WEIGHTS.map(T::load);

    for species_i in 0..species_count {
        let references_i = ref_count[species_i];
        for species_j in 0..=species_i {
            let references_j = ref_count[species_j];
            let block_ij = (species_i * species_count + species_j) * block_stride;
            let block_ji = (species_j * species_count + species_i) * block_stride;
            for reference_i in 0..references_i {
                let ai = &aiw[(species_i * mref + reference_i) * N_FREQUENCIES..][..N_FREQUENCIES];
                let reference_j_limit = if species_i == species_j {
                    reference_i + 1
                } else {
                    references_j
                };
                for reference_j in 0..reference_j_limit {
                    let aj =
                        &aiw[(species_j * mref + reference_j) * N_FREQUENCIES..][..N_FREQUENCIES];
                    let mut sum = T::zero();
                    for frequency in 0..N_FREQUENCIES {
                        sum += (ai[frequency] * aj[frequency]) * weights[frequency];
                    }
                    let coefficient: Real = (prefactor * sum).into();
                    let ij = block_ij + reference_i * mref + reference_j;
                    let ji = block_ji + reference_j * mref + reference_i;
                    c6[ij] = coefficient;
                    if ij != ji {
                        c6[ji] = coefficient;
                    }
                }
            }
        }
    }

    c6
}
