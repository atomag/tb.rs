// This file is part of ctb.rs.
// SPDX-License-Identifier: LGPL-3.0-or-later
//
// Exact translation of simple-dftd3 v1.2.1
// src/dftd3/model.f90 (commit 3425201769e7c56e98e3831f9bdb7be71cfaec0d).

use mctc::env::Real;
use mctc::io::Structure;

use super::reference_data;

const WEIGHTING_FACTOR: Real = 4.0;
const REFERENCE_BLOCK_SIZE: usize = reference_data::MAX_REFERENCE * reference_data::MAX_REFERENCE;

#[derive(Debug, Clone)]
struct ReferenceSpecies {
    count: usize,
    highest_reference: usize,
    coordination: [Real; reference_data::MAX_REFERENCE],
}

#[derive(Debug, Clone)]
pub(super) struct D3Model {
    atomic_numbers: Vec<usize>,
    atom_species: Vec<usize>,
    reference_species: Vec<ReferenceSpecies>,
    reference_c6: Vec<[Real; REFERENCE_BLOCK_SIZE]>,
    pub(super) covalent_radii: Vec<Real>,
    pub(super) r4r2: Vec<Real>,
    pub(super) vdw_radii: Vec<Real>,
}

#[derive(Debug)]
pub(super) struct AtomicC6 {
    pub(super) values: Vec<Real>,
    /// Directional derivative: entry `(i, j)` is d C6(i,j) / d CN(i).
    pub(super) derivatives: Vec<Real>,
}

impl D3Model {
    pub(super) fn new(structure: &Structure) -> Result<Self, String> {
        let atomic_numbers = structure
            .elements
            .iter()
            .map(|element| element.atomic_number() as usize)
            .collect::<Vec<_>>();
        if let Some(unsupported) = atomic_numbers
            .iter()
            .copied()
            .find(|&number| number == 0 || number > reference_data::MAX_ELEMENT)
        {
            return Err(format!(
                "DFT-D3 supports atomic numbers 1..={}, received Z={unsupported}",
                reference_data::MAX_ELEMENT
            ));
        }

        let covalent_radii = atomic_numbers
            .iter()
            .copied()
            .map(reference_data::covalent_radius)
            .collect();
        let r4r2 = atomic_numbers
            .iter()
            .copied()
            .map(reference_data::r4r2)
            .collect();

        let mut species_by_element = [usize::MAX; reference_data::MAX_ELEMENT + 1];
        let mut species_atomic_numbers = Vec::new();
        let mut reference_species = Vec::new();
        let mut atom_species = Vec::with_capacity(atomic_numbers.len());
        for &atomic_number in &atomic_numbers {
            let mut species = species_by_element[atomic_number];
            if species == usize::MAX {
                species = reference_species.len();
                species_by_element[atomic_number] = species;
                species_atomic_numbers.push(atomic_number);

                let count = reference_data::reference_count(atomic_number);
                let mut coordination = [0.0; reference_data::MAX_REFERENCE];
                let mut highest_reference = 0;
                let mut highest_cn = Real::NEG_INFINITY;
                for reference in 0..count {
                    let reference_cn = reference_data::reference_cn(atomic_number, reference);
                    coordination[reference] = reference_cn;
                    if reference_cn > highest_cn {
                        highest_cn = reference_cn;
                        highest_reference = reference;
                    }
                }
                reference_species.push(ReferenceSpecies {
                    count,
                    highest_reference,
                    coordination,
                });
            }
            atom_species.push(species);
        }

        let nspecies = reference_species.len();
        let mut reference_c6 = vec![[0.0; REFERENCE_BLOCK_SIZE]; nspecies * nspecies];
        for species_i in 0..nspecies {
            let atomic_number_i = species_atomic_numbers[species_i];
            let references_i = reference_species[species_i].count;
            for species_j in 0..nspecies {
                let atomic_number_j = species_atomic_numbers[species_j];
                let references_j = reference_species[species_j].count;
                let block = &mut reference_c6[species_i * nspecies + species_j];
                for reference_i in 0..references_i {
                    let row = reference_i * reference_data::MAX_REFERENCE;
                    for reference_j in 0..references_j {
                        block[row + reference_j] = reference_data::reference_c6(
                            atomic_number_i,
                            atomic_number_j,
                            reference_i,
                            reference_j,
                        );
                    }
                }
            }
        }

        let natoms = atomic_numbers.len();
        let mut vdw_radii = vec![0.0; natoms * natoms];
        for atom_i in 0..natoms {
            for atom_j in 0..=atom_i {
                let value =
                    reference_data::vdw_radius(atomic_numbers[atom_i], atomic_numbers[atom_j]);
                vdw_radii[atom_i * natoms + atom_j] = value;
                vdw_radii[atom_j * natoms + atom_i] = value;
            }
        }

        Ok(Self {
            atomic_numbers,
            atom_species,
            reference_species,
            reference_c6,
            covalent_radii,
            r4r2,
            vdw_radii,
        })
    }

    #[inline]
    pub(super) fn topology_matches(&self, structure: &Structure) -> bool {
        structure.natoms == self.atomic_numbers.len()
            && structure
                .elements
                .iter()
                .zip(&self.atomic_numbers)
                .all(|(element, &number)| element.atomic_number() as usize == number)
    }

    #[inline]
    pub(super) fn vdw_radius(&self, atom_i: usize, atom_j: usize) -> Real {
        self.vdw_radii[atom_i * self.atomic_numbers.len() + atom_j]
    }

    /// One-based chemical identity assigned by first element occurrence.
    /// This reproduces `mctc_io::structure_type%id`, which is used directly
    /// by simple-dftd3 v1.6.0 Z damping.
    #[inline]
    pub(super) fn species_id(&self, atom: usize) -> usize {
        self.atom_species[atom] + 1
    }

    #[inline]
    fn c6_block(&self, species_i: usize, species_j: usize) -> &[Real; REFERENCE_BLOCK_SIZE] {
        &self.reference_c6[species_i * self.reference_species.len() + species_j]
    }

    fn reference_weights(
        &self,
        coordination: &[Real],
    ) -> Vec<[Real; reference_data::MAX_REFERENCE]> {
        let natoms = self.atomic_numbers.len();
        let mut weights = vec![[0.0; reference_data::MAX_REFERENCE]; natoms];

        for atom in 0..natoms {
            let species = &self.reference_species[self.atom_species[atom]];
            let atom_coordination = coordination[atom];
            let mut normalization = 0.0;
            for reference in 0..species.count {
                let delta = atom_coordination - species.coordination[reference];
                let exponential = (-WEIGHTING_FACTOR * delta * delta).exp();
                weights[atom][reference] = exponential;
                normalization += exponential;
            }

            if normalization == 0.0 || !normalization.is_finite() {
                weights[atom].fill(0.0);
                weights[atom][species.highest_reference] = 1.0;
                continue;
            }

            let inverse_normalization = normalization.recip();
            for reference in 0..species.count {
                let normalized = weights[atom][reference] * inverse_normalization;
                weights[atom][reference] = if normalized.is_finite() {
                    normalized
                } else {
                    0.0
                };
            }
        }

        weights
    }

    fn reference_weights_with_derivatives(
        &self,
        coordination: &[Real],
    ) -> (
        Vec<[Real; reference_data::MAX_REFERENCE]>,
        Vec<[Real; reference_data::MAX_REFERENCE]>,
    ) {
        let natoms = self.atomic_numbers.len();
        let mut weights = vec![[0.0; reference_data::MAX_REFERENCE]; natoms];
        let mut derivatives = vec![[0.0; reference_data::MAX_REFERENCE]; natoms];

        for atom in 0..natoms {
            let species = &self.reference_species[self.atom_species[atom]];
            let atom_coordination = coordination[atom];
            let mut normalization = 0.0;
            let mut normalization_derivative = 0.0;
            for reference in 0..species.count {
                let reference_cn = species.coordination[reference];
                let delta = atom_coordination - reference_cn;
                let exponential = (-WEIGHTING_FACTOR * delta * delta).exp();
                let derivative =
                    2.0 * WEIGHTING_FACTOR * (reference_cn - atom_coordination) * exponential;
                weights[atom][reference] = exponential;
                derivatives[atom][reference] = derivative;
                normalization += exponential;
                normalization_derivative += derivative;
            }

            if normalization == 0.0 || !normalization.is_finite() {
                weights[atom].fill(0.0);
                derivatives[atom].fill(0.0);
                weights[atom][species.highest_reference] = 1.0;
                continue;
            }

            let inverse_normalization = normalization.recip();
            for reference in 0..species.count {
                let exponential = weights[atom][reference];
                let normalized = exponential * inverse_normalization;
                weights[atom][reference] = if normalized.is_finite() {
                    normalized
                } else {
                    0.0
                };
                let derivative = derivatives[atom][reference] * inverse_normalization
                    - exponential
                        * normalization_derivative
                        * inverse_normalization
                        * inverse_normalization;
                derivatives[atom][reference] = if derivative.is_finite() {
                    derivative
                } else {
                    0.0
                };
            }
        }

        (weights, derivatives)
    }

    pub(super) fn atomic_c6_values(&self, coordination: &[Real]) -> Vec<Real> {
        debug_assert_eq!(coordination.len(), self.atomic_numbers.len());
        let natoms = self.atomic_numbers.len();
        let weights = self.reference_weights(coordination);
        let mut values = vec![0.0; natoms * natoms];

        for atom_i in 0..natoms {
            let species_i = self.atom_species[atom_i];
            let references_i = self.reference_species[species_i].count;
            let weights_i = &weights[atom_i];
            for atom_j in 0..=atom_i {
                let species_j = self.atom_species[atom_j];
                let references_j = self.reference_species[species_j].count;
                let weights_j = &weights[atom_j];
                let reference_c6 = self.c6_block(species_i, species_j);
                let mut c6 = 0.0;
                for reference_i in 0..references_i {
                    let row = reference_i * reference_data::MAX_REFERENCE;
                    let weight_i = weights_i[reference_i];
                    for reference_j in 0..references_j {
                        c6 += weight_i * weights_j[reference_j] * reference_c6[row + reference_j];
                    }
                }
                values[atom_i * natoms + atom_j] = c6;
                values[atom_j * natoms + atom_i] = c6;
            }
        }

        values
    }

    pub(super) fn atomic_c6_with_derivatives(&self, coordination: &[Real]) -> AtomicC6 {
        debug_assert_eq!(coordination.len(), self.atomic_numbers.len());
        let natoms = self.atomic_numbers.len();
        let (weights, weight_derivatives) = self.reference_weights_with_derivatives(coordination);
        let mut values = vec![0.0; natoms * natoms];
        let mut derivatives = vec![0.0; natoms * natoms];

        for atom_i in 0..natoms {
            let species_i = self.atom_species[atom_i];
            let references_i = self.reference_species[species_i].count;
            let weights_i = &weights[atom_i];
            let weight_derivatives_i = &weight_derivatives[atom_i];
            for atom_j in 0..=atom_i {
                let species_j = self.atom_species[atom_j];
                let references_j = self.reference_species[species_j].count;
                let weights_j = &weights[atom_j];
                let weight_derivatives_j = &weight_derivatives[atom_j];
                let reference_c6 = self.c6_block(species_i, species_j);
                let mut c6 = 0.0;
                let mut derivative_i = 0.0;
                let mut derivative_j = 0.0;
                for reference_i in 0..references_i {
                    let row = reference_i * reference_data::MAX_REFERENCE;
                    for reference_j in 0..references_j {
                        let coefficient = reference_c6[row + reference_j];
                        c6 += weights_i[reference_i] * weights_j[reference_j] * coefficient;
                        derivative_i += weight_derivatives_i[reference_i]
                            * weights_j[reference_j]
                            * coefficient;
                        derivative_j += weights_i[reference_i]
                            * weight_derivatives_j[reference_j]
                            * coefficient;
                    }
                }
                values[atom_i * natoms + atom_j] = c6;
                values[atom_j * natoms + atom_i] = c6;
                derivatives[atom_i * natoms + atom_j] = derivative_i;
                derivatives[atom_j * natoms + atom_i] = derivative_j;
            }
        }

        AtomicC6 {
            values,
            derivatives,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mctc::io::Element;
    use nalgebra::Point3;

    fn pair() -> Structure {
        Structure::new(
            vec![Element::Carbon, Element::Oxygen],
            vec![Point3::origin(), Point3::new(3.0, 0.0, 0.0)],
        )
        .unwrap()
    }

    #[test]
    fn species_identity_is_one_based_first_occurrence() {
        let structure = Structure::new(
            vec![
                Element::Oxygen,
                Element::Carbon,
                Element::Oxygen,
                Element::Hydrogen,
                Element::Carbon,
            ],
            vec![
                Point3::origin(),
                Point3::new(2.0, 0.0, 0.0),
                Point3::new(4.0, 0.0, 0.0),
                Point3::new(6.0, 0.0, 0.0),
                Point3::new(8.0, 0.0, 0.0),
            ],
        )
        .unwrap();
        let model = D3Model::new(&structure).unwrap();
        let ids: Vec<_> = (0..structure.natoms)
            .map(|atom| model.species_id(atom))
            .collect();
        assert_eq!(ids, [1, 2, 1, 3, 2]);
    }

    #[test]
    fn c6_directional_derivatives_match_finite_difference() {
        let model = D3Model::new(&pair()).unwrap();
        let coordination = [2.3, 1.7];
        let analytic = model.atomic_c6_with_derivatives(&coordination);
        let step = 1.0e-6;
        for atom in 0..2 {
            let mut plus = coordination;
            let mut minus = coordination;
            plus[atom] += step;
            minus[atom] -= step;
            let plus = model.atomic_c6_values(&plus);
            let minus = model.atomic_c6_values(&minus);
            let numerical = (plus[1] - minus[1]) / (2.0 * step);
            let directional = if atom == 0 {
                analytic.derivatives[1]
            } else {
                analytic.derivatives[2]
            };
            assert!((directional - numerical).abs() < 2.0e-8);
        }
    }
}
