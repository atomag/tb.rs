// SPDX-License-Identifier: LGPL-3.0-or-later
//! Shared construction kernels for D4-family reference models.

use mctc::env::Real;

use super::d4::trapzd;

const N_FREQUENCIES: usize = 23;

/// Build reference C6 coefficients from imaginary-frequency polarizabilities.
///
/// `aiw` uses `[frequency][reference][species]` indexing and `ref_count`
/// gives the active reference count for each species. The returned array uses
/// `[species_i][species_j][reference_i][reference_j]` indexing.
///
/// Symmetry-equivalent species/reference pairs are integrated once and copied
/// to the reciprocal slot. This removes the duplicate full-square integration
/// previously carried by each D4-family model constructor.
pub fn precompute_reference_c6(
    aiw: &[Vec<Vec<Real>>],
    ref_count: &[usize],
) -> Vec<Vec<Vec<Vec<Real>>>> {
    assert_eq!(
        aiw.len(),
        N_FREQUENCIES,
        "D4 reference polarizabilities need {N_FREQUENCIES} frequencies"
    );
    let species_count = ref_count.len();
    let max_references = aiw.first().map_or(0, Vec::len);

    for (frequency, reference_rows) in aiw.iter().enumerate() {
        assert_eq!(
            reference_rows.len(),
            max_references,
            "D4 frequency {frequency} has an inconsistent reference count"
        );
        for (reference, species_values) in reference_rows.iter().enumerate() {
            assert_eq!(
                species_values.len(),
                species_count,
                "D4 frequency {frequency} reference {reference} has an inconsistent species count"
            );
        }
    }
    for (species, &count) in ref_count.iter().enumerate() {
        assert!(
            count <= max_references,
            "D4 species {species} has {count} active references, exceeding {max_references}"
        );
    }

    let mut c6 =
        vec![vec![vec![vec![0.0; max_references]; max_references]; species_count]; species_count];
    let prefactor = 3.0 / std::f64::consts::PI;

    for species_i in 0..species_count {
        let references_i = ref_count[species_i];
        for species_j in 0..=species_i {
            let references_j = ref_count[species_j];
            for reference_i in 0..references_i {
                let reference_j_limit = if species_i == species_j {
                    reference_i + 1
                } else {
                    references_j
                };
                for reference_j in 0..reference_j_limit {
                    let mut product = [0.0; N_FREQUENCIES];
                    for frequency in 0..N_FREQUENCIES {
                        product[frequency] = aiw[frequency][reference_i][species_i]
                            * aiw[frequency][reference_j][species_j];
                    }
                    let coefficient = prefactor * trapzd(&product);
                    c6[species_i][species_j][reference_i][reference_j] = coefficient;
                    c6[species_j][species_i][reference_j][reference_i] = coefficient;
                }
            }
        }
    }

    c6
}
