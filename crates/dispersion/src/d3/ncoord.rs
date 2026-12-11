// This file is part of ctb.rs.
// SPDX-License-Identifier: LGPL-3.0-or-later
//
// Exact translation of simple-dftd3 v1.2.1
// src/dftd3/ncoord.f90 (commit 3425201769e7c56e98e3831f9bdb7be71cfaec0d).
//
// Algebra (verified with SymPy, see the scratch script `sympy_d3_cpu.py`):
// with `u = exp(-K (rc/r - 1))` and `cn = 1/(1+u)`,
// `d cn/dr / r = -K rc u / (r^3 (1+u)^2) = -K rc (u cn^2) inv_r^3`.
// One sqrt and two divisions per pair replace one sqrt and four divisions, and
// `u cn^2` stays exact for tiny `u` where `cn (1 - cn)` would cancel to zero.

use mctc::env::Real;
use mctc::io::Structure;
use ndarray::Array2;

use super::model::PARALLEL_MIN_ATOMS;

const KCN: Real = 16.0;
const MIN_DISTANCE_SQUARED: Real = 1.0e-12;

#[inline(always)]
fn exp_count(distance: Real, cutoff_radius: Real) -> Real {
    1.0 / (1.0 + (-KCN * (cutoff_radius / distance - 1.0)).exp())
}

fn add_coordination_numbers_range(
    atoms: std::ops::Range<usize>,
    structure: &Structure,
    translations: &[[Real; 3]],
    cutoff: Real,
    covalent_radii: &[Real],
    coordination: &mut [Real],
) {
    debug_assert_eq!(structure.natoms, covalent_radii.len());

    let cutoff_squared = cutoff * cutoff;

    for atom_i in atoms {
        let position_i = structure.positions[atom_i];
        let radius_i = covalent_radii[atom_i];
        let mut count_i = 0.0;
        for atom_j in 0..=atom_i {
            let position_j = structure.positions[atom_j];
            let reference_distance = radius_i + covalent_radii[atom_j];
            let delta = [
                position_i.x - position_j.x,
                position_i.y - position_j.y,
                position_i.z - position_j.z,
            ];
            let mut count_pair = 0.0;
            for translation in translations {
                let vector = [
                    delta[0] - translation[0],
                    delta[1] - translation[1],
                    delta[2] - translation[2],
                ];
                let distance_squared =
                    vector[0] * vector[0] + vector[1] * vector[1] + vector[2] * vector[2];
                if distance_squared > cutoff_squared || distance_squared < MIN_DISTANCE_SQUARED {
                    continue;
                }
                count_pair += exp_count(distance_squared.sqrt(), reference_distance);
            }
            count_i += count_pair;
            if atom_i != atom_j {
                coordination[atom_j] += count_pair;
            }
        }
        coordination[atom_i] += count_i;
    }
}

/// Accumulate the CN-chain-rule gradient (flat `(natoms, 3)`) and, when `SIGMA`, the
/// periodic virial (flat row-major 3x3, symmetric by construction) for rows `atoms`.
///
/// Molecular callers use `SIGMA = false` and derive the virial in O(N) from the gradient:
/// each pair adds `g` to atom `i` and `-g` to atom `j` while the loop virial adds
/// `g (x) (r_i - r_j)`, hence `sigma = sum_a grad_a (x) r_a` (verified with SymPy).
#[allow(clippy::too_many_arguments)]
fn add_coordination_number_derivatives_range<const SIGMA: bool>(
    atoms: std::ops::Range<usize>,
    structure: &Structure,
    translations: &[[Real; 3]],
    cutoff: Real,
    covalent_radii: &[Real],
    energy_derivative: &[Real],
    gradient: &mut [Real],
    sigma: &mut [Real],
) {
    debug_assert_eq!(structure.natoms, covalent_radii.len());
    debug_assert_eq!(structure.natoms, energy_derivative.len());
    debug_assert_eq!(gradient.len(), 3 * structure.natoms);
    debug_assert_eq!(sigma.len(), 9);

    let cutoff_squared = cutoff * cutoff;
    // Unique entries xx, xy, xz, yy, yz, zz of the symmetric rank-one image updates.
    let mut virial = [0.0; 6];

    for atom_i in atoms {
        let position_i = structure.positions[atom_i];
        let radius_i = covalent_radii[atom_i];
        let derivative_i = energy_derivative[atom_i];
        let mut gradient_i = [0.0; 3];
        for atom_j in 0..=atom_i {
            let derivative_sum = derivative_i + energy_derivative[atom_j];
            if derivative_sum == 0.0 {
                continue;
            }
            let position_j = structure.positions[atom_j];
            let reference_distance = radius_i + covalent_radii[atom_j];
            let delta = [
                position_i.x - position_j.x,
                position_i.y - position_j.y,
                position_i.z - position_j.z,
            ];
            let same_atom = atom_i == atom_j;
            // `-K rc` times derivative factor shared by gradient and virial.
            let prefactor = -KCN * reference_distance;
            for translation in translations {
                let vector = [
                    delta[0] - translation[0],
                    delta[1] - translation[1],
                    delta[2] - translation[2],
                ];
                let distance_squared =
                    vector[0] * vector[0] + vector[1] * vector[1] + vector[2] * vector[2];
                if distance_squared > cutoff_squared || distance_squared < MIN_DISTANCE_SQUARED {
                    continue;
                }

                let inverse_distance = 1.0 / distance_squared.sqrt();
                let exponential = (-KCN * (reference_distance * inverse_distance - 1.0)).exp();
                let count = 1.0 / (1.0 + exponential);
                // dcn/dr / r
                let radial = prefactor
                    * (exponential * count * count)
                    * (inverse_distance * inverse_distance * inverse_distance);

                if !same_atom {
                    let scale = radial * derivative_sum;
                    let value = [scale * vector[0], scale * vector[1], scale * vector[2]];
                    gradient_i[0] += value[0];
                    gradient_i[1] += value[1];
                    gradient_i[2] += value[2];
                    let target = &mut gradient[3 * atom_j..3 * atom_j + 3];
                    target[0] -= value[0];
                    target[1] -= value[1];
                    target[2] -= value[2];
                }
                if SIGMA {
                    // Self-images carry one atom's derivative; pairs carry both.
                    let strain = radial
                        * if same_atom {
                            derivative_i
                        } else {
                            derivative_sum
                        };
                    let sx = strain * vector[0];
                    virial[0] += sx * vector[0];
                    virial[1] += sx * vector[1];
                    virial[2] += sx * vector[2];
                    let sy = strain * vector[1];
                    virial[3] += sy * vector[1];
                    virial[4] += sy * vector[2];
                    virial[5] += strain * vector[2] * vector[2];
                }
            }
        }
        let target = &mut gradient[3 * atom_i..3 * atom_i + 3];
        target[0] += gradient_i[0];
        target[1] += gradient_i[1];
        target[2] += gradient_i[2];
    }

    if SIGMA {
        sigma[0] += virial[0];
        sigma[1] += virial[1];
        sigma[2] += virial[2];
        sigma[3] += virial[1];
        sigma[4] += virial[3];
        sigma[5] += virial[4];
        sigma[6] += virial[2];
        sigma[7] += virial[4];
        sigma[8] += virial[5];
    }
}

/// Molecular virial from the gradient generated by this routine alone, O(N).
/// Positions are taken relative to the centroid (the gradient sums to zero) for conditioning.
pub(super) fn add_molecular_sigma(structure: &Structure, delta: &[Real], sigma: &mut Array2<Real>) {
    let n = structure.natoms;
    let mut centroid = [0.0; 3];
    for position in &structure.positions {
        centroid[0] += position.x;
        centroid[1] += position.y;
        centroid[2] += position.z;
    }
    let inverse_count = 1.0 / n as Real;
    for value in &mut centroid {
        *value *= inverse_count;
    }
    let mut virial = [[0.0; 3]; 3];
    for (atom, position) in structure.positions.iter().enumerate() {
        let r = [
            position.x - centroid[0],
            position.y - centroid[1],
            position.z - centroid[2],
        ];
        for row in 0..3 {
            let g = delta[3 * atom + row];
            for column in 0..3 {
                virial[row][column] += g * r[column];
            }
        }
    }
    for row in 0..3 {
        for column in 0..3 {
            sigma[[row, column]] += virial[row][column];
        }
    }
}

pub(super) fn coordination_numbers(
    structure: &Structure,
    translations: &[[Real; 3]],
    cutoff: Real,
    radii: &[Real],
) -> Vec<Real> {
    let mut cn = vec![0.0; structure.natoms];
    add_coordination_numbers_range(
        0..structure.natoms,
        structure,
        translations,
        cutoff,
        radii,
        &mut cn,
    );
    cn
}

#[inline]
fn run_serial(structure: &Structure) -> bool {
    structure.periodic == mctc::io::PeriodicBoundary::None && structure.natoms < PARALLEL_MIN_ATOMS
}

pub(super) fn coordination_numbers_parallel(
    structure: &Structure,
    translations: &[[Real; 3]],
    cutoff: Real,
    radii: &[Real],
    execution: &super::execution::Execution,
) -> super::Result<Vec<Real>> {
    // Tiny molecules: the decomposition below only depends on the atom count, never on the
    // worker count, so this threshold keeps results thread-independent.
    if run_serial(structure) {
        return Ok(coordination_numbers(structure, translations, cutoff, radii));
    }
    let n = structure.natoms;
    let ranges = super::execution::pair_row_ranges(n);
    let stride = n.div_ceil(16) * 16 + 16;
    let mut scratch = vec![0.0; ranges.len() * stride];
    execution.for_each_chunk_mut(&mut scratch, stride, |i, data| {
        add_coordination_numbers_range(
            ranges[i].clone(),
            structure,
            translations,
            cutoff,
            radii,
            &mut data[..n],
        );
    })?;
    // Ordered reduction; a range only touches atoms `< range.end`.
    let mut cn = vec![0.0; n];
    for (range, part) in ranges.iter().zip(scratch.chunks(stride)) {
        for (a, b) in cn.iter_mut().zip(&part[..range.end]) {
            *a += b;
        }
    }
    Ok(cn)
}

pub(super) fn add_coordination_number_derivatives(
    structure: &Structure,
    translations: &[[Real; 3]],
    cutoff: Real,
    radii: &[Real],
    dedcn: &[Real],
    gradient: &mut Array2<Real>,
    sigma: &mut Array2<Real>,
) {
    let n = structure.natoms;
    let mut delta = vec![0.0; 3 * n];
    let mut virial = [0.0; 9];
    if structure.periodic == mctc::io::PeriodicBoundary::None {
        add_coordination_number_derivatives_range::<false>(
            0..n,
            structure,
            translations,
            cutoff,
            radii,
            dedcn,
            &mut delta,
            &mut virial,
        );
        add_molecular_sigma(structure, &delta, sigma);
    } else {
        add_coordination_number_derivatives_range::<true>(
            0..n,
            structure,
            translations,
            cutoff,
            radii,
            dedcn,
            &mut delta,
            &mut virial,
        );
        for (a, b) in sigma.iter_mut().zip(&virial) {
            *a += b;
        }
    }
    for (a, b) in gradient.iter_mut().zip(&delta) {
        *a += b;
    }
}

pub(super) fn add_coordination_number_derivatives_parallel(
    structure: &Structure,
    translations: &[[Real; 3]],
    cutoff: Real,
    radii: &[Real],
    dedcn: &[Real],
    gradient: &mut Array2<Real>,
    sigma: &mut Array2<Real>,
    execution: &super::execution::Execution,
) -> super::Result<()> {
    if run_serial(structure) {
        add_coordination_number_derivatives(
            structure,
            translations,
            cutoff,
            radii,
            dedcn,
            gradient,
            sigma,
        );
        return Ok(());
    }
    let molecular = structure.periodic == mctc::io::PeriodicBoundary::None;
    let n = structure.natoms;
    let ranges = super::execution::pair_row_ranges(n);
    let stride = (3 * n + 9).div_ceil(16) * 16 + 16;
    let mut scratch = vec![0.0; ranges.len() * stride];
    execution.for_each_chunk_mut(&mut scratch, stride, |i, data| {
        let (g, data) = data.split_at_mut(3 * n);
        let s = &mut data[..9];
        if molecular {
            add_coordination_number_derivatives_range::<false>(
                ranges[i].clone(),
                structure,
                translations,
                cutoff,
                radii,
                dedcn,
                g,
                s,
            );
        } else {
            add_coordination_number_derivatives_range::<true>(
                ranges[i].clone(),
                structure,
                translations,
                cutoff,
                radii,
                dedcn,
                g,
                s,
            );
        }
    })?;
    // Ordered reduction; a range only touches atoms `< range.end`.
    let mut delta = vec![0.0; 3 * n];
    for (range, part) in ranges.iter().zip(scratch.chunks(stride)) {
        for (a, b) in delta.iter_mut().zip(&part[..3 * range.end]) {
            *a += b;
        }
        if !molecular {
            for (a, b) in sigma.iter_mut().zip(&part[3 * n..3 * n + 9]) {
                *a += b;
            }
        }
    }
    if molecular {
        add_molecular_sigma(structure, &delta, sigma);
    }
    for (a, b) in gradient.iter_mut().zip(&delta) {
        *a += b;
    }
    Ok(())
}
