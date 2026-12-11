// This file is part of ctb.rs.
// SPDX-License-Identifier: LGPL-3.0-or-later
//
// Exact translation of simple-dftd3 v1.2.1
// src/dftd3/model.f90 (commit 3425201769e7c56e98e3831f9bdb7be71cfaec0d).

use mctc::env::Real;
use mctc::io::Structure;

use super::execution::Execution;
use super::reference_data;
use super::Result as ExecutionResult;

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
    /// Species (first-occurrence element identity) of every atom.
    pub(super) species_index: Vec<usize>,
    pub(super) nspecies: usize,
    reference_species: Vec<ReferenceSpecies>,
    reference_c6: Vec<[Real; REFERENCE_BLOCK_SIZE]>,
    pub(super) covalent_radii: Vec<Real>,
    pub(super) r4r2: Vec<Real>,
    /// `[si * nspecies + sj]` scaled vdW radius (symmetric).
    pub(super) species_vdw_radii: Vec<Real>,
    /// `[si * nspecies + sj]` equal to `3 * r4r2[si] * r4r2[sj]` (the C8/C6 ratio).
    pub(super) species_r4r2_ratio: Vec<Real>,
    /// `[si * nspecies + sj]` equal to `sqrt(species_r4r2_ratio)`.
    pub(super) species_r4r2_sqrt: Vec<Real>,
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
            let species = &self.reference_species[self.species_index[i]];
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
            let si = self.species_index[i];
            for j in 0..=i {
                let sj = self.species_index[j];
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
        let mut species_index = Vec::with_capacity(atomic_numbers.len());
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
            species_index.push(species);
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

        let species_r4r2: Vec<Real> = species_atomic_numbers
            .iter()
            .copied()
            .map(reference_data::r4r2)
            .collect();
        let mut species_vdw_radii = vec![0.0; nspecies * nspecies];
        let mut species_r4r2_ratio = vec![0.0; nspecies * nspecies];
        let mut species_r4r2_sqrt = vec![0.0; nspecies * nspecies];
        for species_i in 0..nspecies {
            for species_j in 0..nspecies {
                let index = species_i * nspecies + species_j;
                let ratio = 3.0 * species_r4r2[species_i] * species_r4r2[species_j];
                species_vdw_radii[index] = reference_data::vdw_radius(
                    species_atomic_numbers[species_i],
                    species_atomic_numbers[species_j],
                );
                species_r4r2_ratio[index] = ratio;
                species_r4r2_sqrt[index] = ratio.sqrt();
            }
        }

        Ok(Self {
            atomic_numbers,
            species_index,
            nspecies,
            reference_species,
            reference_c6,
            covalent_radii,
            r4r2,
            species_vdw_radii,
            species_r4r2_ratio,
            species_r4r2_sqrt,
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
        self.species_vdw_radii
            [self.species_index[atom_i] * self.nspecies + self.species_index[atom_j]]
    }

    /// One-based chemical identity assigned by first element occurrence.
    /// This reproduces `mctc_io::structure_type%id`, which is used directly
    /// by simple-dftd3 v1.6.0 Z damping.
    #[inline]
    #[allow(dead_code)]
    pub(super) fn species_id(&self, atom: usize) -> usize {
        self.species_index[atom] + 1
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
            let species = &self.reference_species[self.species_index[atom]];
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
            let species = &self.reference_species[self.species_index[atom]];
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

    /// Serial reference: full lower triangle, mirrored. Per-pair arithmetic is identical to
    /// [`Self::atomic_c6_values_parallel`], so both produce bitwise equal matrices.
    pub(super) fn atomic_c6_values(&self, coordination: &[Real]) -> Vec<Real> {
        debug_assert_eq!(coordination.len(), self.atomic_numbers.len());
        let natoms = self.atomic_numbers.len();
        let weights = self.reference_weights(coordination);
        let mut values = vec![0.0; natoms * natoms];

        for atom_i in 0..natoms {
            let species_i = self.species_index[atom_i];
            let references_i = self.reference_species[species_i].count;
            for atom_j in 0..=atom_i {
                let species_j = self.species_index[atom_j];
                let (c6, _, _) = pair_c6::<false, false>(
                    self.c6_block(species_i, species_j),
                    references_i,
                    self.reference_species[species_j].count,
                    &weights[atom_i],
                    &NO_WEIGHTS,
                    &weights[atom_j],
                    &NO_WEIGHTS,
                );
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
            let species_i = self.species_index[atom_i];
            let references_i = self.reference_species[species_i].count;
            for atom_j in 0..=atom_i {
                let species_j = self.species_index[atom_j];
                let (c6, derivative_i, derivative_j) = pair_c6::<true, true>(
                    self.c6_block(species_i, species_j),
                    references_i,
                    self.reference_species[species_j].count,
                    &weights[atom_i],
                    &weight_derivatives[atom_i],
                    &weights[atom_j],
                    &weight_derivatives[atom_j],
                );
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

    /// Fill complete rows `rows` of the symmetric matrices. Entry `(i, j)` is always evaluated
    /// in the canonical `(max, min)` orientation, so the matrices are bitwise symmetric and
    /// identical to the serial reference regardless of row partitioning or thread count.
    fn fill_c6_rows<const DERIVATIVES: bool>(
        &self,
        rows: std::ops::Range<usize>,
        weights: &[[Real; reference_data::MAX_REFERENCE]],
        weight_derivatives: &[[Real; reference_data::MAX_REFERENCE]],
        values: &mut [Real],
        derivatives: &mut [Real],
    ) {
        let natoms = self.atomic_numbers.len();
        for (local, atom_i) in rows.enumerate() {
            let species_i = self.species_index[atom_i];
            let references_i = self.reference_species[species_i].count;
            let wi = &weights[atom_i];
            let dwi = if DERIVATIVES {
                &weight_derivatives[atom_i]
            } else {
                &NO_WEIGHTS
            };
            let row = local * natoms..(local + 1) * natoms;
            let values_row = &mut values[row.clone()];
            for atom_j in 0..atom_i {
                let species_j = self.species_index[atom_j];
                let (c6, derivative_i, _) = pair_c6::<DERIVATIVES, false>(
                    self.c6_block(species_i, species_j),
                    references_i,
                    self.reference_species[species_j].count,
                    wi,
                    dwi,
                    &weights[atom_j],
                    &NO_WEIGHTS,
                );
                values_row[atom_j] = c6;
                if DERIVATIVES {
                    derivatives[row.start + atom_j] = derivative_i;
                }
            }
            // Includes the diagonal: like the serial reference, `(i, i)` stores dC6/dCN_J.
            for atom_j in atom_i..natoms {
                let species_j = self.species_index[atom_j];
                let (c6, _, derivative_j) = pair_c6::<false, DERIVATIVES>(
                    self.c6_block(species_j, species_i),
                    self.reference_species[species_j].count,
                    references_i,
                    &weights[atom_j],
                    &NO_WEIGHTS,
                    wi,
                    dwi,
                );
                values_row[atom_j] = c6;
                if DERIVATIVES {
                    derivatives[row.start + atom_j] = derivative_j;
                }
            }
        }
    }

    /// Deterministic parallel [`Self::atomic_c6_values`]. Every matrix element is computed
    /// independently with fixed arithmetic, so the result is bitwise independent of threads.
    pub(super) fn atomic_c6_values_parallel(
        &self,
        coordination: &[Real],
        execution: &Execution,
    ) -> ExecutionResult<Vec<Real>> {
        let natoms = self.atomic_numbers.len();
        if execution.threads == 1 || natoms < PARALLEL_MIN_ATOMS {
            return Ok(self.atomic_c6_values(coordination));
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            use rayon::prelude::*;
            debug_assert_eq!(coordination.len(), natoms);
            let weights = self.reference_weights(coordination);
            let mut values = vec![0.0; natoms * natoms];
            execution.install(|| {
                values
                    .par_chunks_mut(C6_ROW_BLOCK * natoms)
                    .enumerate()
                    .with_max_len(1)
                    .for_each(|(block, chunk)| {
                        let start = block * C6_ROW_BLOCK;
                        let end = (start + C6_ROW_BLOCK).min(natoms);
                        self.fill_c6_rows::<false>(start..end, &weights, &[], chunk, &mut []);
                    });
                Ok(())
            })?;
            Ok(values)
        }
        #[cfg(target_arch = "wasm32")]
        {
            Ok(self.atomic_c6_values(coordination))
        }
    }

    /// Deterministic parallel [`Self::atomic_c6_with_derivatives`] (bitwise equal to it).
    pub(super) fn atomic_c6_with_derivatives_parallel(
        &self,
        coordination: &[Real],
        execution: &Execution,
    ) -> ExecutionResult<AtomicC6> {
        let natoms = self.atomic_numbers.len();
        if execution.threads == 1 || natoms < PARALLEL_MIN_ATOMS {
            return Ok(self.atomic_c6_with_derivatives(coordination));
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            use rayon::prelude::*;
            debug_assert_eq!(coordination.len(), natoms);
            let (weights, weight_derivatives) =
                self.reference_weights_with_derivatives(coordination);
            let mut values = vec![0.0; natoms * natoms];
            let mut derivatives = vec![0.0; natoms * natoms];
            execution.install(|| {
                values
                    .par_chunks_mut(C6_ROW_BLOCK * natoms)
                    .zip(derivatives.par_chunks_mut(C6_ROW_BLOCK * natoms))
                    .enumerate()
                    .with_max_len(1)
                    .for_each(|(block, (value_chunk, derivative_chunk))| {
                        let start = block * C6_ROW_BLOCK;
                        let end = (start + C6_ROW_BLOCK).min(natoms);
                        self.fill_c6_rows::<true>(
                            start..end,
                            &weights,
                            &weight_derivatives,
                            value_chunk,
                            derivative_chunk,
                        );
                    });
                Ok(())
            })?;
            Ok(AtomicC6 {
                values,
                derivatives,
            })
        }
        #[cfg(target_arch = "wasm32")]
        {
            Ok(self.atomic_c6_with_derivatives(coordination))
        }
    }
}

const NO_WEIGHTS: [Real; reference_data::MAX_REFERENCE] = [0.0; reference_data::MAX_REFERENCE];
/// Rows per parallel C6 task; fixed so partitioning never depends on the worker count.
const C6_ROW_BLOCK: usize = 8;
/// Below this size the serial reference is used (identical arithmetic, no task overhead).
pub(super) const PARALLEL_MIN_ATOMS: usize = 64;

/// `(C6, dC6/dCN_I, dC6/dCN_J)` for atoms `I`, `J` with reference blocks `c[a][b]`.
///
/// `sum_ab c_ab wI_a wJ_b = sum_a wI_a r_a` with `r_a = sum_b c_ab wJ_b`; likewise
/// `dC6/dCN_I = sum_a dwI_a r_a` and `dC6/dCN_J = sum_a wI_a q_a`, `q_a = sum_b c_ab dwJ_b`.
/// This costs one multiply per `(a, b)` per output instead of two.
#[inline(always)]
fn pair_c6<const DERIVATIVE_I: bool, const DERIVATIVE_J: bool>(
    block: &[Real; REFERENCE_BLOCK_SIZE],
    references_i: usize,
    references_j: usize,
    weights_i: &[Real; reference_data::MAX_REFERENCE],
    weight_derivatives_i: &[Real; reference_data::MAX_REFERENCE],
    weights_j: &[Real; reference_data::MAX_REFERENCE],
    weight_derivatives_j: &[Real; reference_data::MAX_REFERENCE],
) -> (Real, Real, Real) {
    let wj = &weights_j[..references_j];
    let dwj = &weight_derivatives_j[..references_j];
    let mut c6 = 0.0;
    let mut derivative_i = 0.0;
    let mut derivative_j = 0.0;
    for reference_i in 0..references_i {
        let start = reference_i * reference_data::MAX_REFERENCE;
        let row = &block[start..start + references_j];
        let mut row_sum = 0.0;
        for (coefficient, weight) in row.iter().zip(wj) {
            row_sum += coefficient * weight;
        }
        c6 += weights_i[reference_i] * row_sum;
        if DERIVATIVE_I {
            derivative_i += weight_derivatives_i[reference_i] * row_sum;
        }
        if DERIVATIVE_J {
            let mut derivative_row_sum = 0.0;
            for (coefficient, weight) in row.iter().zip(dwj) {
                derivative_row_sum += coefficient * weight;
            }
            derivative_j += weights_i[reference_i] * derivative_row_sum;
        }
    }
    (c6, derivative_i, derivative_j)
}
