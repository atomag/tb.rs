// This file is part of ctb.rs.
// SPDX-License-Identifier: LGPL-3.0-or-later
//
// Exact translation of simple-dftd3 v1.2.1
// src/dftd3/damping/rational.f90
// (commit 3425201769e7c56e98e3831f9bdb7be71cfaec0d).

use mctc::env::Real;
use mctc::io::Structure;
use ndarray::Array2;

use super::model::{AtomicC6, D3Model};
use super::D3Parameters;

#[inline]
fn pair_terms(
    parameters: D3Parameters,
    r4r2_i: Real,
    r4r2_j: Real,
    distance_squared: Real,
) -> (Real, Real) {
    let ratio = 3.0 * r4r2_i * r4r2_j;
    let damping_radius = parameters.a1 * ratio.sqrt() + parameters.a2;
    let inverse_6 = 1.0 / (distance_squared.powi(3) + damping_radius.powi(6));
    let inverse_8 = 1.0 / (distance_squared.powi(4) + damping_radius.powi(8));
    let energy_factor = parameters.s6 * inverse_6 + parameters.s8 * ratio * inverse_8;

    let derivative_6 = -6.0 * distance_squared.powi(2) * inverse_6 * inverse_6;
    let derivative_8 = -8.0 * distance_squared.powi(3) * inverse_8 * inverse_8;
    let gradient_factor = parameters.s6 * derivative_6 + parameters.s8 * ratio * derivative_8;
    (energy_factor, gradient_factor)
}

pub(super) fn add_two_body_energy(
    parameters: D3Parameters,
    structure: &Structure,
    translations: &[[Real; 3]],
    cutoff: Real,
    model: &D3Model,
    c6: &[Real],
    energies: &mut [Real],
) {
    if parameters.s6.abs() < Real::EPSILON && parameters.s8.abs() < Real::EPSILON {
        return;
    }

    let natoms = structure.natoms;
    let cutoff_squared = cutoff * cutoff;
    for atom_i in 0..natoms {
        let position_i = structure.positions[atom_i];
        for atom_j in 0..=atom_i {
            let position_j = structure.positions[atom_j];
            let c6_ij = c6[atom_j * natoms + atom_i];
            for translation in translations {
                let vector = [
                    position_i.x - position_j.x - translation[0],
                    position_i.y - position_j.y - translation[1],
                    position_i.z - position_j.z - translation[2],
                ];
                let distance_squared =
                    vector[0] * vector[0] + vector[1] * vector[1] + vector[2] * vector[2];
                if distance_squared > cutoff_squared || distance_squared < Real::EPSILON {
                    continue;
                }
                let (energy_factor, _) = pair_terms(
                    parameters,
                    model.r4r2[atom_i],
                    model.r4r2[atom_j],
                    distance_squared,
                );
                let energy = -0.5 * c6_ij * energy_factor;
                energies[atom_i] += energy;
                if atom_i != atom_j {
                    energies[atom_j] += energy;
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn add_two_body_derivatives(
    parameters: D3Parameters,
    structure: &Structure,
    translations: &[[Real; 3]],
    cutoff: Real,
    model: &D3Model,
    c6: &AtomicC6,
    energies: &mut [Real],
    energy_derivative_cn: &mut [Real],
    gradient: &mut Array2<Real>,
    sigma: &mut Array2<Real>,
) {
    if parameters.s6.abs() < Real::EPSILON && parameters.s8.abs() < Real::EPSILON {
        return;
    }

    let natoms = structure.natoms;
    let cutoff_squared = cutoff * cutoff;
    for atom_i in 0..natoms {
        let position_i = structure.positions[atom_i];
        for atom_j in 0..=atom_i {
            let position_j = structure.positions[atom_j];
            let c6_ij = c6.values[atom_j * natoms + atom_i];
            for translation in translations {
                let vector = [
                    position_i.x - position_j.x - translation[0],
                    position_i.y - position_j.y - translation[1],
                    position_i.z - position_j.z - translation[2],
                ];
                let distance_squared =
                    vector[0] * vector[0] + vector[1] * vector[1] + vector[2] * vector[2];
                if distance_squared > cutoff_squared || distance_squared < Real::EPSILON {
                    continue;
                }

                let (energy_factor, gradient_factor) = pair_terms(
                    parameters,
                    model.r4r2[atom_i],
                    model.r4r2[atom_j],
                    distance_squared,
                );
                let atom_energy = -0.5 * c6_ij * energy_factor;
                let pair_gradient = [
                    -c6_ij * gradient_factor * vector[0],
                    -c6_ij * gradient_factor * vector[1],
                    -c6_ij * gradient_factor * vector[2],
                ];

                energies[atom_i] += atom_energy;
                energy_derivative_cn[atom_i] -=
                    c6.derivatives[atom_i * natoms + atom_j] * energy_factor;
                for row in 0..3 {
                    for column in 0..3 {
                        sigma[[row, column]] += 0.5 * pair_gradient[row] * vector[column];
                    }
                }

                if atom_i != atom_j {
                    energies[atom_j] += atom_energy;
                    energy_derivative_cn[atom_j] -=
                        c6.derivatives[atom_j * natoms + atom_i] * energy_factor;
                    for cartesian in 0..3 {
                        gradient[[atom_i, cartesian]] += pair_gradient[cartesian];
                        gradient[[atom_j, cartesian]] -= pair_gradient[cartesian];
                    }
                    for row in 0..3 {
                        for column in 0..3 {
                            sigma[[row, column]] += 0.5 * pair_gradient[row] * vector[column];
                        }
                    }
                }
            }
        }
    }
}

pub(super) fn pairwise_two_body(
    parameters: D3Parameters,
    structure: &Structure,
    translations: &[[Real; 3]],
    cutoff: Real,
    model: &D3Model,
    c6: &[Real],
) -> Array2<Real> {
    let natoms = structure.natoms;
    let mut pairwise = Array2::zeros((natoms, natoms));
    if parameters.s6.abs() < Real::EPSILON && parameters.s8.abs() < Real::EPSILON {
        return pairwise;
    }

    let cutoff_squared = cutoff * cutoff;
    for atom_i in 0..natoms {
        let position_i = structure.positions[atom_i];
        for atom_j in 0..=atom_i {
            let position_j = structure.positions[atom_j];
            let c6_ij = c6[atom_j * natoms + atom_i];
            for translation in translations {
                let vector = [
                    position_i.x - position_j.x - translation[0],
                    position_i.y - position_j.y - translation[1],
                    position_i.z - position_j.z - translation[2],
                ];
                let distance_squared =
                    vector[0] * vector[0] + vector[1] * vector[1] + vector[2] * vector[2];
                if distance_squared > cutoff_squared || distance_squared < Real::EPSILON {
                    continue;
                }
                let (energy_factor, _) = pair_terms(
                    parameters,
                    model.r4r2[atom_i],
                    model.r4r2[atom_j],
                    distance_squared,
                );
                let energy = -0.5 * c6_ij * energy_factor;
                pairwise[[atom_j, atom_i]] += energy;
                if atom_i != atom_j {
                    pairwise[[atom_i, atom_j]] += energy;
                }
            }
        }
    }
    pairwise
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rational_pair_radial_derivative_matches_finite_difference() {
        let parameters = D3Parameters::new(1.0, 0.7875, 1.0, 0.4289, 4.4407);
        let r4r2_i = 2.2;
        let r4r2_j = 3.1;
        let distance = 7.3;
        let step = 1.0e-6;
        let energy = |r: Real| pair_terms(parameters, r4r2_i, r4r2_j, r * r).0;
        let numerical = (energy(distance + step) - energy(distance - step)) / (2.0 * step);
        let (_, radial_squared_derivative) =
            pair_terms(parameters, r4r2_i, r4r2_j, distance * distance);
        let analytic = radial_squared_derivative * distance;
        assert!((analytic - numerical).abs() < 2.0e-14);
    }
}
