//! Periodic Gaussian EEQ interaction matrix.
//! Source: ref/multicharge/src/multicharge/model/eeq.f90, get_amat_3d.

use super::{get_eeq_eta, get_eeq_rad, SQRT_2_OVER_PI};
use mctc::io::Structure;
use nalgebra::{DMatrix, Matrix3, Vector3};
use std::f64::consts::PI;

fn translations(cell: &Matrix3<f64>, radius: f64) -> Option<Vec<Vector3<f64>>> {
    let inverse = cell.try_inverse()?;
    let bounds: [i32; 3] =
        std::array::from_fn(|axis| (radius * inverse.row(axis).norm()).ceil() as i32 + 1);
    let mut result = Vec::new();
    for i in -bounds[0]..=bounds[0] {
        for j in -bounds[1]..=bounds[1] {
            for k in -bounds[2]..=bounds[2] {
                result.push(cell * Vector3::new(i as f64, j as f64, k as f64));
            }
        }
    }
    Some(result)
}

struct Ewald {
    alpha: f64,
    radii: Vec<f64>,
    positions: Vec<Vector3<f64>>,
    direct_radius: f64,
    direct: Vec<Vector3<f64>>,
    reciprocal_terms: Vec<(Vector3<f64>, f64)>,
}

fn ewald(structure: &Structure) -> Option<Ewald> {
    let cell = &structure.lattice.as_ref()?.vectors;
    let inverse = cell.try_inverse()?;
    let volume = cell.determinant().abs();
    if !volume.is_finite() || volume <= 0.0 {
        return None;
    }
    let alpha = PI.sqrt() / volume.cbrt();
    let tail = (-1e-15_f64.ln()).sqrt();
    let radii: Vec<_> = structure
        .elements
        .iter()
        .map(|element| get_eeq_rad(element.atomic_number()))
        .collect();
    let widest = radii.iter().copied().fold(0.0, f64::max);
    let direct_radius = tail / alpha.min(1.0 / (2.0_f64.sqrt() * widest));
    let positions: Vec<_> = structure
        .positions
        .iter()
        .map(|position| {
            let fractional = inverse * position.coords;
            cell * fractional.map(|value| value - value.floor())
        })
        .collect();
    let extent = cell.column_iter().map(|column| column.norm()).sum::<f64>();
    let direct = translations(cell, direct_radius + extent)?;
    let reciprocal = 2.0 * PI * inverse.transpose();
    let reciprocal_radius = 2.0 * alpha * tail;
    let reciprocal_terms: Vec<_> = translations(&reciprocal, reciprocal_radius)?
        .into_iter()
        .filter_map(|vector| {
            let squared = vector.norm_squared();
            (squared > 1e-20 && squared <= reciprocal_radius.powi(2)).then(|| {
                (
                    vector,
                    4.0 * PI / volume * (-squared / (4.0 * alpha * alpha)).exp() / squared,
                )
            })
        })
        .collect();
    Some(Ewald {
        alpha,
        radii,
        positions,
        direct_radius,
        direct,
        reciprocal_terms,
    })
}

pub(super) fn fill_coulomb_matrix(structure: &Structure, matrix: &mut DMatrix<f64>) -> Option<()> {
    let Ewald {
        alpha,
        radii,
        positions,
        direct_radius,
        direct,
        reciprocal_terms,
    } = ewald(structure)?;
    for i in 0..structure.natoms {
        for j in 0..=i {
            let displacement = positions[j] - positions[i];
            let gamma = 1.0 / (radii[i].powi(2) + radii[j].powi(2)).sqrt();
            let mut value = 0.0;
            for translation in &direct {
                let radius = (displacement + translation).norm();
                if radius > 1e-12 && radius <= direct_radius {
                    value += (libm::erfc(alpha * radius) - libm::erfc(gamma * radius)) / radius;
                }
            }
            for (vector, weight) in &reciprocal_terms {
                value += weight * displacement.dot(vector).cos();
            }
            if i == j {
                value += get_eeq_eta(structure.elements[i].atomic_number())
                    + SQRT_2_OVER_PI / radii[i]
                    - 2.0 * alpha / PI.sqrt();
            }
            matrix[(i, j)] = value;
            matrix[(j, i)] = value;
        }
    }
    Some(())
}

/// Contract −zᵀ(dA)q using the same image sums as the charge matrix.
pub(super) fn contract_coulomb_derivatives(
    structure: &Structure,
    charges: &[f64],
    adjoint: &[f64],
    gradient: &mut [Vector3<f64>],
    virial: &mut Matrix3<f64>,
) -> Option<()> {
    let Ewald {
        alpha,
        radii,
        positions,
        direct_radius,
        direct,
        reciprocal_terms,
    } = ewald(structure)?;
    for i in 0..structure.natoms {
        for j in 0..=i {
            let displacement = positions[j] - positions[i];
            let gamma = 1.0 / (radii[i].powi(2) + radii[j].powi(2)).sqrt();
            let weight =
                -adjoint[i] * charges[j] - if i == j { 0.0 } else { adjoint[j] * charges[i] };
            let mut pair_gradient = Vector3::zeros();
            let mut pair_virial = Matrix3::zeros();
            for translation in &direct {
                let vector = displacement + translation;
                let radius = vector.norm();
                if radius <= 1e-12 || radius > direct_radius {
                    continue;
                }
                let value = (libm::erfc(alpha * radius) - libm::erfc(gamma * radius)) / radius;
                let slope = (2.0 / PI.sqrt()
                    * (gamma * (-(gamma * radius).powi(2)).exp()
                        - alpha * (-(alpha * radius).powi(2)).exp())
                    - value)
                    / radius.powi(2);
                pair_gradient += slope * vector;
                pair_virial += slope * vector * vector.transpose();
            }
            for (vector, coefficient) in &reciprocal_terms {
                let phase = displacement.dot(vector);
                pair_gradient -= coefficient * phase.sin() * vector;
                pair_virial += coefficient
                    * phase.cos()
                    * ((2.0 / vector.norm_squared() + 0.5 / alpha.powi(2))
                        * vector
                        * vector.transpose()
                        - Matrix3::identity());
            }
            if i != j {
                gradient[j] += weight * pair_gradient;
                gradient[i] -= weight * pair_gradient;
            }
            *virial += weight * pair_virial;
        }
    }
    // Alpha derivatives add a constant matrix. Their contraction vanishes
    // because the fixed-charge adjoint satisfies sum(z_atomic) = 0.
    Some(())
}
