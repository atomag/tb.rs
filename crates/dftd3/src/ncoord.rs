// This file is part of ctb.rs.
// SPDX-License-Identifier: LGPL-3.0-or-later
//
// Exact translation of simple-dftd3 v1.2.1
// src/dftd3/ncoord.f90 (commit 3425201769e7c56e98e3831f9bdb7be71cfaec0d).

use mctc::env::Real;
use mctc::io::Structure;
use ndarray::{Array2, ArrayViewMut2};

const KCN: Real = 16.0;
const MIN_DISTANCE_SQUARED: Real = 1.0e-12;

#[inline]
fn exp_count(distance: Real, cutoff_radius: Real) -> Real {
    1.0 / (1.0 + (-KCN * (cutoff_radius / distance - 1.0)).exp())
}

#[inline]
fn exp_count_derivative(distance: Real, cutoff_radius: Real) -> Real {
    let exponential = (-KCN * (cutoff_radius / distance - 1.0)).exp();
    (-KCN * cutoff_radius * exponential)
        / (distance * distance * (exponential + 1.0) * (exponential + 1.0))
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
        for atom_j in 0..=atom_i {
            let position_j = structure.positions[atom_j];
            let reference_distance = covalent_radii[atom_i] + covalent_radii[atom_j];
            for translation in translations {
                let vector = [
                    position_i.x - position_j.x - translation[0],
                    position_i.y - position_j.y - translation[1],
                    position_i.z - position_j.z - translation[2],
                ];
                let distance_squared =
                    vector[0] * vector[0] + vector[1] * vector[1] + vector[2] * vector[2];
                if distance_squared > cutoff_squared || distance_squared < MIN_DISTANCE_SQUARED {
                    continue;
                }
                let count = exp_count(distance_squared.sqrt(), reference_distance);
                coordination[atom_i] += count;
                if atom_i != atom_j {
                    coordination[atom_j] += count;
                }
            }
        }
    }
}

fn add_coordination_number_derivatives_range(
    atoms: std::ops::Range<usize>,
    structure: &Structure,
    translations: &[[Real; 3]],
    cutoff: Real,
    covalent_radii: &[Real],
    energy_derivative: &[Real],
    mut gradient: ArrayViewMut2<'_, Real>,
    mut sigma: ArrayViewMut2<'_, Real>,
) {
    debug_assert_eq!(structure.natoms, covalent_radii.len());
    debug_assert_eq!(structure.natoms, energy_derivative.len());
    debug_assert_eq!(gradient.dim(), (structure.natoms, 3));
    debug_assert_eq!(sigma.dim(), (3, 3));

    let cutoff_squared = cutoff * cutoff;

    for atom_i in atoms {
        let position_i = structure.positions[atom_i];
        for atom_j in 0..=atom_i {
            let position_j = structure.positions[atom_j];
            let reference_distance = covalent_radii[atom_i] + covalent_radii[atom_j];
            let derivative_sum = energy_derivative[atom_i] + energy_derivative[atom_j];
            for translation in translations {
                let vector = [
                    position_i.x - position_j.x - translation[0],
                    position_i.y - position_j.y - translation[1],
                    position_i.z - position_j.z - translation[2],
                ];
                let distance_squared =
                    vector[0] * vector[0] + vector[1] * vector[1] + vector[2] * vector[2];
                if distance_squared > cutoff_squared || distance_squared < MIN_DISTANCE_SQUARED {
                    continue;
                }

                let distance = distance_squared.sqrt();
                let radial = exp_count_derivative(distance, reference_distance) / distance;
                let count_derivative = [radial * vector[0], radial * vector[1], radial * vector[2]];

                for cartesian in 0..3 {
                    let value = count_derivative[cartesian] * derivative_sum;
                    gradient[[atom_i, cartesian]] += value;
                    gradient[[atom_j, cartesian]] -= value;
                }

                let strain_factor = energy_derivative[atom_i]
                    + if atom_i != atom_j {
                        energy_derivative[atom_j]
                    } else {
                        0.0
                    };
                for row in 0..3 {
                    for column in 0..3 {
                        sigma[[row, column]] +=
                            count_derivative[row] * vector[column] * strain_factor;
                    }
                }
            }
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

pub(super) fn coordination_numbers_parallel(
    structure: &Structure,
    translations: &[[Real; 3]],
    cutoff: Real,
    radii: &[Real],
    execution: &super::execution::Execution,
) -> super::Result<Vec<Real>> {
    if structure.periodic == mctc::io::PeriodicBoundary::None {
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
    let mut cn = vec![0.0; n];
    for part in scratch.chunks(stride) {
        for (a, b) in cn.iter_mut().zip(&part[..n]) {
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
    add_coordination_number_derivatives_range(
        0..structure.natoms,
        structure,
        translations,
        cutoff,
        radii,
        dedcn,
        gradient.view_mut(),
        sigma.view_mut(),
    );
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
    if structure.periodic == mctc::io::PeriodicBoundary::None {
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
    let n = structure.natoms;
    let ranges = super::execution::pair_row_ranges(n);
    let stride = (3 * n + 9).div_ceil(16) * 16 + 16;
    let mut scratch = vec![0.0; ranges.len() * stride];
    execution.for_each_chunk_mut(&mut scratch, stride, |i, data| {
        let (g, data) = data.split_at_mut(3 * n);
        let g = ArrayViewMut2::from_shape((n, 3), g).expect("contiguous CN gradients");
        let s = ArrayViewMut2::from_shape((3, 3), &mut data[..9]).expect("CN virial");
        add_coordination_number_derivatives_range(
            ranges[i].clone(),
            structure,
            translations,
            cutoff,
            radii,
            dedcn,
            g,
            s,
        );
    })?;
    for part in scratch.chunks(stride) {
        for (a, b) in gradient.iter_mut().zip(&part[..3 * n]) {
            *a += b;
        }
        for (a, b) in sigma.iter_mut().zip(&part[3 * n..3 * n + 9]) {
            *a += b;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exponential_counter_derivative_matches_finite_difference() {
        let distance = 3.7;
        let reference = 2.9;
        let step = 1.0e-6;
        let numerical = (exp_count(distance + step, reference)
            - exp_count(distance - step, reference))
            / (2.0 * step);
        let analytic = exp_count_derivative(distance, reference);
        assert!((analytic - numerical).abs() < 2.0e-10);
    }
}
