// SPDX-License-Identifier: LGPL-3.0-or-later
//! Shared construction kernels for D4-family reference models.

use mctc::env::Real;

use super::d4::trapzd;

const N_FREQUENCIES: usize = 23;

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
    let prefactor = 3.0 / std::f64::consts::PI;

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
                    let mut product = [0.0; N_FREQUENCIES];
                    for frequency in 0..N_FREQUENCIES {
                        product[frequency] = ai[frequency] * aj[frequency];
                    }
                    let coefficient = prefactor * trapzd(&product);
                    c6[block_ij + reference_i * mref + reference_j] = coefficient;
                    c6[block_ji + reference_j * mref + reference_i] = coefficient;
                }
            }
        }
    }

    c6
}
