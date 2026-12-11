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
    /// Value, two first partials, and three second partials in (CN_i, CN_j).
    pub(super) fn c6_curvature(&self, cn: &[Real]) -> Vec<[Real; 6]> {
        let n = cn.len();
        let (w, dw) = self.reference_weights_with_derivatives(cn);
        let mut ddw = vec![[0.0; reference_data::MAX_REFERENCE]; n];
        for i in 0..n {
            let species = &self.reference_species[self.atom_species[i]];
            let mean: f64 = (0..species.count)
                .map(|a| w[i][a] * species.coordination[a])
                .sum();
            let mut variance = 0.0;
            for a in 0..species.count {
                let slope = 2.0 * WEIGHTING_FACTOR * (species.coordination[a] - mean);
                ddw[i][a] = slope * slope;
                variance += w[i][a] * ddw[i][a];
            }
            for a in 0..species.count {
                ddw[i][a] = w[i][a] * (ddw[i][a] - variance);
            }
        }
        let mut pairs = vec![[0.0; 6]; n * n];
        for i in 0..n {
            let si = self.atom_species[i];
            for j in 0..=i {
                let sj = self.atom_species[j];
                let block = self.c6_block(si, sj);
                let mut p = [0.0; 6];
                for a in 0..self.reference_species[si].count {
                    for b in 0..self.reference_species[sj].count {
                        let v = block[a * reference_data::MAX_REFERENCE + b];
                        p[0] += v * w[i][a] * w[j][b];
                        p[1] += v * dw[i][a] * w[j][b];
                        p[2] += v * w[i][a] * dw[j][b];
                        p[3] += v * ddw[i][a] * w[j][b];
                        p[4] += v * dw[i][a] * dw[j][b];
                        p[5] += v * w[i][a] * ddw[j][b];
                    }
                }
                pairs[i * n + j] = p;
                pairs[j * n + i] = [p[0], p[2], p[1], p[5], p[4], p[3]];
            }
        }
        pairs
    }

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
                for reference in 0..count {
                    let reference_cn = reference_data::reference_cn(atomic_number, reference);
                    coordination[reference] = reference_cn;
                }
                reference_species.push(ReferenceSpecies {
                    count,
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
            let row = &mut weights[atom][..species.count];
            let mut largest = Real::NEG_INFINITY;
            for (weight, reference) in row.iter_mut().zip(species.coordination) {
                let delta = coordination[atom] - reference;
                *weight = -WEIGHTING_FACTOR * delta * delta;
                largest = largest.max(*weight);
            }
            // Subtract a common log weight. The largest exponential is exactly one.
            let mut sum = 0.0;
            for weight in row.iter_mut() {
                *weight = (*weight - largest).exp();
                sum += *weight;
            }
            for weight in row {
                *weight /= sum;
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
        let weights = self.reference_weights(coordination);
        let mut derivatives = vec![[0.0; reference_data::MAX_REFERENCE]; weights.len()];
        for (atom, row) in weights.iter().enumerate() {
            let species = &self.reference_species[self.atom_species[atom]];
            let mean: f64 = row
                .iter()
                .zip(species.coordination)
                .map(|(w, cn)| w * cn)
                .sum();
            for reference in 0..species.count {
                derivatives[atom][reference] = 2.0
                    * WEIGHTING_FACTOR
                    * row[reference]
                    * (species.coordination[reference] - mean);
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
