// This file is part of ctb.rs.
// SPDX-License-Identifier: LGPL-3.0-or-later
//
// Exact translation of simple-dftd3 v1.2.1
// src/dftd3/damping/atm.f90
// (commit 3425201769e7c56e98e3831f9bdb7be71cfaec0d).

use mctc::env::Real;
use mctc::io::Structure;
use ndarray::Array2;

#[cfg(test)]
use super::model::AtomicC6;
use super::model::D3Model;

const RS9: Real = 4.0 / 3.0;

#[inline]
pub(super) fn triple_scale(atom_i: usize, atom_j: usize, atom_k: usize) -> Real {
    if atom_i == atom_j {
        if atom_i == atom_k {
            1.0 / 6.0
        } else {
            0.5
        }
    } else if atom_i != atom_k && atom_j != atom_k {
        1.0
    } else {
        0.5
    }
}

#[inline]
pub(super) fn geometry_terms(
    r2_ij: Real,
    r2_ik: Real,
    r2_jk: Real,
    damping_radius_product: Real,
    exponent: Real,
) -> (Real, Real, Real, Real) {
    let distance_product_squared = r2_ij * r2_ik * r2_jk;
    let distance_product = distance_product_squared.sqrt();
    let distance_product_cubed = distance_product_squared * distance_product;
    let distance_product_fifth = distance_product_cubed * distance_product_squared;
    let damping =
        1.0 / (1.0 + 6.0 * (damping_radius_product / distance_product).powf(exponent / 3.0));
    let angular =
        0.375 * (r2_ij + r2_jk - r2_ik) * (r2_ij - r2_jk + r2_ik) * (-r2_ij + r2_jk + r2_ik)
            / distance_product_fifth
            + 1.0 / distance_product_cubed;
    (angular, damping, distance_product_fifth, distance_product)
}

#[cfg(test)]
pub(super) fn add_three_body_energy(
    s9: Real,
    alp: Real,
    structure: &Structure,
    translations: &[[Real; 3]],
    cutoff: Real,
    model: &D3Model,
    c6: &[Real],
    energies: &mut [Real],
) {
    if s9.abs() < Real::EPSILON {
        return;
    }

    let natoms = structure.natoms;
    let cutoff_squared = cutoff * cutoff;
    let exponent = alp + 2.0;
    for atom_i in 0..natoms {
        let position_i = structure.positions[atom_i];
        for atom_j in 0..=atom_i {
            let position_j = structure.positions[atom_j];
            let c6_ij = c6[atom_j * natoms + atom_i];
            let r0_ij = RS9 * model.vdw_radius(atom_j, atom_i);
            for translation_j in translations {
                let vector_ij = [
                    position_j.x + translation_j[0] - position_i.x,
                    position_j.y + translation_j[1] - position_i.y,
                    position_j.z + translation_j[2] - position_i.z,
                ];
                let r2_ij = squared_norm(vector_ij);
                if r2_ij > cutoff_squared || r2_ij < Real::EPSILON {
                    continue;
                }
                for atom_k in 0..=atom_j {
                    let position_k = structure.positions[atom_k];
                    let c6_ik = c6[atom_k * natoms + atom_i];
                    let c6_jk = c6[atom_k * natoms + atom_j];
                    let c9 = -s9 * (c6_ij * c6_ik * c6_jk).abs().sqrt();
                    let r0 = r0_ij
                        * (RS9 * model.vdw_radius(atom_k, atom_i))
                        * (RS9 * model.vdw_radius(atom_k, atom_j));
                    let multiplicity = triple_scale(atom_i, atom_j, atom_k);
                    for translation_k in translations {
                        let vector_ik = [
                            position_k.x + translation_k[0] - position_i.x,
                            position_k.y + translation_k[1] - position_i.y,
                            position_k.z + translation_k[2] - position_i.z,
                        ];
                        let r2_ik = squared_norm(vector_ik);
                        if r2_ik > cutoff_squared || r2_ik < Real::EPSILON {
                            continue;
                        }
                        let vector_jk = [
                            position_k.x + translation_k[0] - position_j.x - translation_j[0],
                            position_k.y + translation_k[1] - position_j.y - translation_j[1],
                            position_k.z + translation_k[2] - position_j.z - translation_j[2],
                        ];
                        let r2_jk = squared_norm(vector_jk);
                        if r2_jk > cutoff_squared || r2_jk < Real::EPSILON {
                            continue;
                        }

                        let (angular, damping, _, _) =
                            geometry_terms(r2_ij, r2_ik, r2_jk, r0, exponent);
                        let triple_energy = angular * damping * c9 * multiplicity;
                        let atom_energy = -triple_energy / 3.0;
                        energies[atom_i] += atom_energy;
                        energies[atom_j] += atom_energy;
                        energies[atom_k] += atom_energy;
                    }
                }
            }
        }
    }
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(super) fn add_three_body_derivatives(
    s9: Real,
    alp: Real,
    cartesian_multiplicity: bool,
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
    if s9.abs() < Real::EPSILON {
        return;
    }

    let natoms = structure.natoms;
    let cutoff_squared = cutoff * cutoff;
    let exponent = alp + 2.0;
    for atom_i in 0..natoms {
        let position_i = structure.positions[atom_i];
        for atom_j in 0..=atom_i {
            let position_j = structure.positions[atom_j];
            let c6_ij = c6.values[atom_j * natoms + atom_i];
            let r0_ij = RS9 * model.vdw_radius(atom_j, atom_i);
            for translation_j in translations {
                let vector_ij = [
                    position_j.x + translation_j[0] - position_i.x,
                    position_j.y + translation_j[1] - position_i.y,
                    position_j.z + translation_j[2] - position_i.z,
                ];
                let r2_ij = squared_norm(vector_ij);
                if r2_ij > cutoff_squared || r2_ij < Real::EPSILON {
                    continue;
                }
                for atom_k in 0..=atom_j {
                    let position_k = structure.positions[atom_k];
                    let c6_ik = c6.values[atom_k * natoms + atom_i];
                    let c6_jk = c6.values[atom_k * natoms + atom_j];
                    let c9 = -s9 * (c6_ij * c6_ik * c6_jk).abs().sqrt();
                    let r0 = r0_ij
                        * (RS9 * model.vdw_radius(atom_k, atom_i))
                        * (RS9 * model.vdw_radius(atom_k, atom_j));
                    let multiplicity = triple_scale(atom_i, atom_j, atom_k);
                    let gradient_multiplicity = if cartesian_multiplicity {
                        multiplicity
                    } else {
                        1.0
                    };
                    for translation_k in translations {
                        let vector_ik = [
                            position_k.x + translation_k[0] - position_i.x,
                            position_k.y + translation_k[1] - position_i.y,
                            position_k.z + translation_k[2] - position_i.z,
                        ];
                        let r2_ik = squared_norm(vector_ik);
                        if r2_ik > cutoff_squared || r2_ik < Real::EPSILON {
                            continue;
                        }
                        let vector_jk = [
                            position_k.x + translation_k[0] - position_j.x - translation_j[0],
                            position_k.y + translation_k[1] - position_j.y - translation_j[1],
                            position_k.z + translation_k[2] - position_j.z - translation_j[2],
                        ];
                        let r2_jk = squared_norm(vector_jk);
                        if r2_jk > cutoff_squared || r2_jk < Real::EPSILON {
                            continue;
                        }

                        let (angular, damping, r5, distance_product) =
                            geometry_terms(r2_ij, r2_ik, r2_jk, r0, exponent);
                        let rr = angular * damping;
                        let damping_derivative = -2.0
                            * exponent
                            * (r0 / distance_product).powf(exponent / 3.0)
                            * damping
                            * damping;

                        let derivative_ij = angular_derivative(r2_ij, r2_jk, r2_ik, r5);
                        let derivative_ik = angular_derivative(r2_ik, r2_jk, r2_ij, r5);
                        let derivative_jk = angular_derivative(r2_jk, r2_ik, r2_ij, r5);
                        let gradient_ij = scaled_vector(
                            vector_ij,
                            c9 * (-derivative_ij * damping + angular * damping_derivative) / r2_ij,
                        );
                        let gradient_ik = scaled_vector(
                            vector_ik,
                            c9 * (-derivative_ik * damping + angular * damping_derivative) / r2_ik,
                        );
                        let gradient_jk = scaled_vector(
                            vector_jk,
                            c9 * (-derivative_jk * damping + angular * damping_derivative) / r2_jk,
                        );

                        let triple_energy = rr * c9 * multiplicity;
                        let atom_energy = -triple_energy / 3.0;
                        energies[atom_i] += atom_energy;
                        energies[atom_j] += atom_energy;
                        energies[atom_k] += atom_energy;

                        for cartesian in 0..3 {
                            gradient[[atom_i, cartesian]] -= gradient_multiplicity
                                * (gradient_ij[cartesian] + gradient_ik[cartesian]);
                            gradient[[atom_j, cartesian]] += gradient_multiplicity
                                * (gradient_ij[cartesian] - gradient_jk[cartesian]);
                            gradient[[atom_k, cartesian]] += gradient_multiplicity
                                * (gradient_ik[cartesian] + gradient_jk[cartesian]);
                        }
                        for row in 0..3 {
                            for column in 0..3 {
                                sigma[[row, column]] += multiplicity
                                    * (gradient_ij[row] * vector_ij[column]
                                        + gradient_ik[row] * vector_ik[column]
                                        + gradient_jk[row] * vector_jk[column]);
                            }
                        }

                        energy_derivative_cn[atom_i] -= 0.5
                            * triple_energy
                            * (c6.derivatives[atom_i * natoms + atom_j] / c6_ij
                                + c6.derivatives[atom_i * natoms + atom_k] / c6_ik);
                        energy_derivative_cn[atom_j] -= 0.5
                            * triple_energy
                            * (c6.derivatives[atom_j * natoms + atom_i] / c6_ij
                                + c6.derivatives[atom_j * natoms + atom_k] / c6_jk);
                        energy_derivative_cn[atom_k] -= 0.5
                            * triple_energy
                            * (c6.derivatives[atom_k * natoms + atom_i] / c6_ik
                                + c6.derivatives[atom_k * natoms + atom_j] / c6_jk);
                    }
                }
            }
        }
    }
}

pub(super) fn pairwise_three_body(
    s9: Real,
    alp: Real,
    structure: &Structure,
    translations: &[[Real; 3]],
    cutoff: Real,
    model: &D3Model,
    c6: &[Real],
) -> Array2<Real> {
    let natoms = structure.natoms;
    let mut pairwise = Array2::zeros((natoms, natoms));
    if s9.abs() < Real::EPSILON {
        return pairwise;
    }

    let cutoff_squared = cutoff * cutoff;
    let exponent = alp + 2.0;
    for atom_i in 0..natoms {
        let position_i = structure.positions[atom_i];
        for atom_j in 0..=atom_i {
            let position_j = structure.positions[atom_j];
            let c6_ij = c6[atom_j * natoms + atom_i];
            let r0_ij = RS9 * model.vdw_radius(atom_j, atom_i);
            for translation_j in translations {
                let vector_ij = [
                    position_j.x + translation_j[0] - position_i.x,
                    position_j.y + translation_j[1] - position_i.y,
                    position_j.z + translation_j[2] - position_i.z,
                ];
                let r2_ij = squared_norm(vector_ij);
                if r2_ij > cutoff_squared || r2_ij < Real::EPSILON {
                    continue;
                }
                for atom_k in 0..=atom_j {
                    let position_k = structure.positions[atom_k];
                    let c6_ik = c6[atom_k * natoms + atom_i];
                    let c6_jk = c6[atom_k * natoms + atom_j];
                    let c9 = -s9 * (c6_ij * c6_ik * c6_jk).abs().sqrt();
                    let r0 = r0_ij
                        * (RS9 * model.vdw_radius(atom_k, atom_i))
                        * (RS9 * model.vdw_radius(atom_k, atom_j));
                    let multiplicity = triple_scale(atom_i, atom_j, atom_k);
                    for translation_k in translations {
                        let vector_ik = [
                            position_k.x + translation_k[0] - position_i.x,
                            position_k.y + translation_k[1] - position_i.y,
                            position_k.z + translation_k[2] - position_i.z,
                        ];
                        let r2_ik = squared_norm(vector_ik);
                        if r2_ik > cutoff_squared || r2_ik < Real::EPSILON {
                            continue;
                        }
                        let vector_jk = [
                            position_k.x + translation_k[0] - position_j.x - translation_j[0],
                            position_k.y + translation_k[1] - position_j.y - translation_j[1],
                            position_k.z + translation_k[2] - position_j.z - translation_j[2],
                        ];
                        let r2_jk = squared_norm(vector_jk);
                        if r2_jk > cutoff_squared || r2_jk < Real::EPSILON {
                            continue;
                        }
                        let (angular, damping, _, _) =
                            geometry_terms(r2_ij, r2_ik, r2_jk, r0, exponent);
                        let energy = angular * damping * c9 * multiplicity / 6.0;
                        pairwise[[atom_j, atom_i]] -= energy;
                        pairwise[[atom_k, atom_i]] -= energy;
                        pairwise[[atom_i, atom_j]] -= energy;
                        pairwise[[atom_k, atom_j]] -= energy;
                        pairwise[[atom_i, atom_k]] -= energy;
                        pairwise[[atom_j, atom_k]] -= energy;
                    }
                }
            }
        }
    }
    pairwise
}

#[inline]
fn squared_norm(vector: [Real; 3]) -> Real {
    vector[0] * vector[0] + vector[1] * vector[1] + vector[2] * vector[2]
}

#[cfg(test)]
#[inline]
fn scaled_vector(vector: [Real; 3], scale: Real) -> [Real; 3] {
    [scale * vector[0], scale * vector[1], scale * vector[2]]
}

#[inline]
pub(super) fn angular_derivative(primary: Real, other_a: Real, other_b: Real, r5: Real) -> Real {
    -0.375
        * (primary.powi(3)
            + primary.powi(2) * (other_a + other_b)
            + primary
                * (3.0 * other_a * other_a + 2.0 * other_a * other_b + 3.0 * other_b * other_b)
            - 5.0 * (other_a - other_b).powi(2) * (other_a + other_b))
        / r5
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn multiplicities_match_upstream_logic() {
        assert_eq!(triple_scale(2, 2, 2), 1.0 / 6.0);
        assert_eq!(triple_scale(2, 2, 1), 0.5);
        assert_eq!(triple_scale(2, 1, 0), 1.0);
        assert_eq!(triple_scale(2, 1, 1), 0.5);
        assert_eq!(triple_scale(2, 1, 2), 0.5);
    }
}
