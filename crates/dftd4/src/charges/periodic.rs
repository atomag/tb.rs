//! Periodic Gaussian EEQ interaction matrix.
//! Source: ref/multicharge/src/multicharge/model/eeq.f90, get_amat_3d.

use super::{get_eeq_eta, get_eeq_rad, SQRT_2_OVER_PI};
use mctc::io::Structure;
use nalgebra::{DMatrix, Matrix3, Vector3};
use std::{f64::consts::PI, sync::OnceLock};

pub(crate) fn translations(cell: &Matrix3<f64>, radius: f64) -> Option<Vec<Vector3<f64>>> {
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

pub(crate) struct Ewald {
    pub(crate) alpha: f64,
    pub(crate) radii: Vec<f64>,
    positions: Vec<Vector3<f64>>,
    pub(crate) direct_radius: f64,
    pub(crate) cell: Matrix3<f64>,
    pub(crate) inverse: Matrix3<f64>,
    reciprocal_terms: Vec<(Vector3<f64>, f64)>,
    phases: Vec<[f64; 2]>, // cos/sin(G.r_i) in reciprocal-major order
    // Only populated on the first response; immutable for the lifetime of this geometry.
    direct_pairs: OnceLock<Option<Vec<(Vector3<f64>, Matrix3<f64>)>>>,
}

// Enumerate exactly the lattice images within the real-space Ewald sphere.
// Reciprocal-lattice row norms bound the first two integer translations.
// With them fixed, the final integer interval follows from a quadratic root.
// The +/-1 guard retains floating-point cutoff-boundary images; the final
// Cartesian distance test is unchanged.
fn integer_bounds(center: f64, half_width: f64) -> Option<(i32, i32)> {
    let low = (center - half_width).ceil() - 1.0;
    let high = (center + half_width).floor() + 1.0;
    if !low.is_finite()
        || !high.is_finite()
        || low < f64::from(i32::MIN)
        || high > f64::from(i32::MAX)
    {
        return None;
    }
    Some((low as i32, high as i32))
}

pub(crate) fn visit_direct_images_indexed(
    ewald: &Ewald,
    displacement: Vector3<f64>,
    mut visit: impl FnMut([i32; 3], Vector3<f64>, f64),
) -> Option<()> {
    let radius = ewald.direct_radius;
    let r2_max = radius * radius;
    let fractional = ewald.inverse * displacement;
    let (xmin, xmax) = integer_bounds(-fractional.x, radius * ewald.inverse.row(0).norm())?;
    let (ymin, ymax) = integer_bounds(-fractional.y, radius * ewald.inverse.row(1).norm())?;
    let a = ewald.cell.column(0).into_owned();
    let b = ewald.cell.column(1).into_owned();
    let c = ewald.cell.column(2).into_owned();
    let cc = c.dot(&c);
    if !cc.is_finite() || cc <= 0.0 {
        return None;
    }
    for ix in xmin..=xmax {
        for iy in ymin..=ymax {
            let base = displacement + a * f64::from(ix) + b * f64::from(iy);
            let bc = base.dot(&c);
            let discriminant = bc * bc - cc * (base.norm_squared() - r2_max);
            if !discriminant.is_finite() {
                return None;
            }
            if discriminant < 0.0 {
                continue;
            }
            let center = -bc / cc;
            let half_width = discriminant.sqrt() / cc;
            let (zmin, zmax) = integer_bounds(center, half_width)?;
            for iz in zmin..=zmax {
                // Match the existing Cartesian image construction and final cutoff.
                let translation =
                    ewald.cell * Vector3::new(f64::from(ix), f64::from(iy), f64::from(iz));
                let vector = displacement + translation;
                let r = vector.norm();
                if r > 1.0e-12 && r <= radius {
                    visit([ix, iy, iz], vector, r);
                }
            }
        }
    }
    Some(())
}

fn visit_direct_images(
    ewald: &Ewald,
    displacement: Vector3<f64>,
    mut visit: impl FnMut(Vector3<f64>, f64),
) -> Option<()> {
    visit_direct_images_indexed(ewald, displacement, |_, vector, r| visit(vector, r))
}

pub(super) fn ewald(structure: &Structure) -> Option<Ewald> {
    let cell = &structure.lattice.as_ref()?.vectors;
    let inverse = cell.try_inverse()?;
    let volume = cell.determinant().abs();
    if !volume.is_finite() || volume <= 0.0 {
        return None;
    }
    let tail = (-1e-15_f64.ln()).sqrt();
    let radii: Vec<_> = structure
        .elements
        .iter()
        .map(|element| get_eeq_rad(element.atomic_number()))
        .collect();
    let widest = radii.iter().copied().fold(0.0, f64::max);
    let alpha_cap = if widest > 0.0 {
        1.0 / (2.0_f64.sqrt() * widest)
    } else {
        f64::INFINITY
    };
    let alpha = (2.4 * PI.sqrt() / volume.cbrt()).min(alpha_cap);
    let direct_radius = tail / alpha;
    let positions: Vec<_> = structure
        .positions
        .iter()
        .map(|position| {
            let fractional = inverse * position.coords;
            cell * fractional.map(|value| value - value.floor())
        })
        .collect();
    let reciprocal = 2.0 * PI * inverse.transpose();
    let reciprocal_radius = 2.0 * alpha * tail;
    let reciprocal_terms: Vec<_> = translations(&reciprocal, reciprocal_radius)?
        .into_iter()
        .filter_map(|vector| {
            let squared = vector.norm_squared();
            // cos(-G.r)=cos(G.r) and sin(-G.r)=-sin(G.r).
            // G/-G therefore contribute identically to real charge matrices,
            // Cartesian derivatives and the virial. Keep one sign per pair.
            let positive_half = vector.x > 0.0
                || (vector.x == 0.0 && (vector.y > 0.0 || (vector.y == 0.0 && vector.z > 0.0)));
            (squared > 1e-20 && squared <= reciprocal_radius.powi(2) && positive_half).then(|| {
                (
                    vector,
                    8.0 * PI / volume * (-squared / (4.0 * alpha * alpha)).exp() / squared,
                )
            })
        })
        .collect();
    let mut phases = Vec::with_capacity(positions.len() * reciprocal_terms.len());
    for (vector, _) in &reciprocal_terms {
        for position in &positions {
            let (s, c) = vector.dot(position).sin_cos();
            phases.push([c, s]);
        }
    }
    Some(Ewald {
        alpha,
        radii,
        positions,
        direct_radius,
        cell: *cell,
        inverse,
        reciprocal_terms,
        phases,
        direct_pairs: OnceLock::new(),
    })
}

pub(super) fn fill_coulomb_matrix(
    structure: &Structure,
    matrix: &mut DMatrix<f64>,
    ewald: &Ewald,
) -> Option<()> {
    let Ewald {
        alpha,
        radii,
        positions,
        reciprocal_terms,
        phases,
        ..
    } = ewald;
    let alpha = *alpha;
    let n = structure.natoms;
    let ng = reciprocal_terms.len();

    // 1. Reciprocal structure-factor Gram product: C^T C + S^T S via SIMD GEMM.
    if ng > 0 && n > 0 {
        let sqrt_w: Vec<f64> = reciprocal_terms.iter().map(|(_, w)| w.sqrt()).collect();
        let c_mat = DMatrix::from_fn(ng, n, |k, i| sqrt_w[k] * phases[k * n + i][0]);
        let s_mat = DMatrix::from_fn(ng, n, |k, i| sqrt_w[k] * phases[k * n + i][1]);
        let mut gram = c_mat.tr_mul(&c_mat);
        gram += s_mat.tr_mul(&s_mat);
        for i in 0..n {
            for j in 0..=i {
                let v = gram[(i, j)];
                matrix[(i, j)] = v;
                matrix[(j, i)] = v;
            }
        }
    } else {
        for i in 0..n {
            for j in 0..=i {
                matrix[(i, j)] = 0.0;
                matrix[(j, i)] = 0.0;
            }
        }
    }

    // 2. Real-space Ewald pair sums (parallelized across balanced triangular chunks for n >= 48).
    let n_pairs = n * (n + 1) / 2;
    #[cfg(not(target_arch = "wasm32"))]
    let n_threads = if n >= 48 {
        std::thread::available_parallelism()
            .map(|p| p.get().min(16))
            .unwrap_or(1)
    } else {
        1
    };
    #[cfg(target_arch = "wasm32")]
    let n_threads = 1;

    let pairs_flat: Vec<(usize, usize)> = (0..n)
        .flat_map(|i| (0..=i).map(move |j| (i, j)))
        .collect();
    let eval_pair = |&(i, j): &(usize, usize)| -> Option<f64> {
        let displacement = positions[j] - positions[i];
        let gamma = 1.0 / (radii[i].powi(2) + radii[j].powi(2)).sqrt();
        let mut value = 0.0;
        visit_direct_images(ewald, displacement, |_, radius| {
            value += (libm::erfc(alpha * radius) - libm::erfc(gamma * radius)) / radius;
        })?;
        if i == j {
            value += get_eeq_eta(structure.elements[i].atomic_number())
                + SQRT_2_OVER_PI / radii[i]
                - 2.0 * alpha / PI.sqrt();
        }
        Some(value)
    };

    let direct_vals: Vec<f64> = if n_threads <= 1 || n_pairs == 0 {
        let mut out = Vec::with_capacity(n_pairs);
        for pair in &pairs_flat {
            out.push(eval_pair(pair)?);
        }
        out
    } else {
        let chunk_size = n_pairs.div_ceil(n_threads);
        let chunks_res: Vec<Option<Vec<f64>>> = std::thread::scope(|s| {
            let handles: Vec<_> = pairs_flat
                .chunks(chunk_size)
                .map(|chunk| {
                    s.spawn(move || {
                        let mut sub = Vec::with_capacity(chunk.len());
                        for pair in chunk {
                            sub.push(eval_pair(pair)?);
                        }
                        Some(sub)
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().ok().flatten()).collect()
        });
        let mut out = Vec::with_capacity(n_pairs);
        for sub in chunks_res {
            out.extend(sub?);
        }
        out
    };

    for (&(i, j), val) in pairs_flat.iter().zip(direct_vals) {
        let total = matrix[(i, j)] + val;
        matrix[(i, j)] = total;
        matrix[(j, i)] = total;
    }
    Some(())
}

// Geometric real-space derivatives are independent of the charge and adjoint RHS.
// The i>=j triangular ordering is the same as the contraction below.
fn direct_pair(ewald: &Ewald, i: usize, j: usize) -> Option<(Vector3<f64>, Matrix3<f64>)> {
    let displacement = ewald.positions[j] - ewald.positions[i];
    let gamma = 1.0 / (ewald.radii[i].powi(2) + ewald.radii[j].powi(2)).sqrt();
    let mut pair_gradient = Vector3::zeros();
    let mut pair_virial = Matrix3::zeros();
    visit_direct_images(ewald, displacement, |vector, radius| {
        let value = (libm::erfc(ewald.alpha * radius) - libm::erfc(gamma * radius)) / radius;
        let slope = (2.0 / PI.sqrt()
            * (gamma * (-(gamma * radius).powi(2)).exp()
                - ewald.alpha * (-(ewald.alpha * radius).powi(2)).exp())
            - value)
            / radius.powi(2);
        pair_gradient += slope * vector;
        pair_virial += slope * vector * vector.transpose();
    })?;
    Some((pair_gradient, pair_virial))
}

/// Contract −zᵀ(dA)q using the same image sums as the charge matrix.
pub(super) fn contract_coulomb_derivatives(
    structure: &Structure,
    charges: &[f64],
    adjoint: &[f64],
    gradient: &mut [Vector3<f64>],
    virial: &mut Matrix3<f64>,
    ewald: &Ewald,
) -> Option<()> {
    let n = structure.natoms;
    if charges.len() != n || adjoint.len() < n {
        return None;
    }
    // Cache bulk cells up to 1024 atoms (~4 MB at N=1024) and build in parallel for n >= 48.
    let cached = if n <= 1024 {
        Some(
            ewald
                .direct_pairs
                .get_or_init(|| {
                    let pairs_ij: Vec<(usize, usize)> = (0..n)
                        .flat_map(|i| (0..=i).map(move |j| (i, j)))
                        .collect();
                    #[cfg(not(target_arch = "wasm32"))]
                    let n_threads = if n >= 48 {
                        std::thread::available_parallelism()
                            .map(|p| p.get().min(16))
                            .unwrap_or(1)
                    } else {
                        1
                    };
                    #[cfg(target_arch = "wasm32")]
                    let n_threads = 1;

                    if n_threads <= 1 || pairs_ij.is_empty() {
                        let mut pairs = Vec::with_capacity(pairs_ij.len());
                        for (i, j) in pairs_ij {
                            pairs.push(direct_pair(ewald, i, j)?);
                        }
                        Some(pairs)
                    } else {
                        let chunk_size = pairs_ij.len().div_ceil(n_threads);
                        let chunks_res: Vec<Option<Vec<(Vector3<f64>, Matrix3<f64>)>>> =
                            std::thread::scope(|s| {
                                let handles: Vec<_> = pairs_ij
                                    .chunks(chunk_size)
                                    .map(|chunk| {
                                        s.spawn(move || {
                                            let mut sub = Vec::with_capacity(chunk.len());
                                            for &(i, j) in chunk {
                                                sub.push(direct_pair(ewald, i, j)?);
                                            }
                                            Some(sub)
                                        })
                                    })
                                    .collect();
                                handles.into_iter().map(|h| h.join().ok().flatten()).collect()
                            });
                        let mut pairs = Vec::with_capacity(pairs_ij.len());
                        for sub in chunks_res {
                            pairs.extend(sub?);
                        }
                        Some(pairs)
                    }
                })
                .as_ref()?,
        )
    } else {
        None
    };
    for i in 0..n {
        for j in 0..=i {
            let weight =
                -adjoint[i] * charges[j] - if i == j { 0.0 } else { adjoint[j] * charges[i] };
            let uncached;
            let pair = if let Some(pairs) = cached {
                &pairs[i * (i + 1) / 2 + j]
            } else {
                uncached = direct_pair(ewald, i, j)?;
                &uncached
            };
            if i != j {
                gradient[j] += weight * pair.0;
                gradient[i] -= weight * pair.0;
            }
            *virial += weight * pair.1;
        }
    }
    let alpha = ewald.alpha;
    let reciprocal_terms = &ewald.reciprocal_terms;
    let phases = &ewald.phases;
    // The Fourier contraction is -Re[Z*(G) Q(G)] with
    // Q(G)=sum_j q_j exp(iG.r_j), Z(G)=sum_i z_i exp(iG.r_i).
    // It is algebraically identical to the full symmetric pair sum, including
    // diagonal q_i*z_i terms. The gradient uses the exact derivative of this
    // scalar factor, and the virial uses the unchanged Ewald kernel tensor.
    let n = structure.natoms;
    if charges.len() != n || adjoint.len() < n {
        return None;
    }
    for (k, (vector, coefficient)) in reciprocal_terms.iter().enumerate() {
        let mut qc = 0.0;
        let mut qs = 0.0;
        let mut zc = 0.0;
        let mut zs = 0.0;
        for i in 0..n {
            let [c, s] = phases[k * n + i];
            qc += charges[i] * c;
            qs += charges[i] * s;
            zc += adjoint[i] * c;
            zs += adjoint[i] * s;
        }
        let rho = zc * qc + zs * qs;
        *virial -= coefficient
            * rho
            * ((2.0 / vector.norm_squared() + 0.5 / alpha.powi(2)) * vector * vector.transpose()
                - Matrix3::identity());
        for i in 0..n {
            let [c, s] = phases[k * n + i];
            let weight = coefficient
                * ((adjoint[i] * qc + charges[i] * zc) * s
                    - (adjoint[i] * qs + charges[i] * zs) * c);
            gradient[i] += weight * vector;
        }
    }
    // Alpha derivatives add a constant matrix. Their contraction vanishes
    // because the fixed-charge adjoint satisfies sum(z_atomic) = 0.
    Some(())
}

#[cfg(test)]
mod pair_image_bounds_tests {
    use super::*;
    use std::collections::BTreeSet;

    #[test]
    fn analytic_image_ranges_match_full_skew_lattice_enumeration() {
        let cell = Matrix3::from_columns(&[
            Vector3::new(9.0, 0.5, 0.0),
            Vector3::new(2.3, 8.5, 0.4),
            Vector3::new(1.1, 2.0, 7.7),
        ]);
        let inverse = cell.try_inverse().unwrap();
        let radius = 25.0;
        let ewald = Ewald {
            alpha: 0.17,
            radii: Vec::new(),
            positions: Vec::new(),
            direct_radius: radius,
            cell,
            inverse,
            reciprocal_terms: Vec::new(),
            phases: Vec::new(),
            direct_pairs: OnceLock::new(),
        };
        let extent = ewald.cell.column_iter().map(|col| col.norm()).sum::<f64>();
        let old_images = translations(&ewald.cell, radius + extent).unwrap();
        for displacement in [
            Vector3::zeros(),
            Vector3::new(3.1, -2.8, 1.5),
            Vector3::new(-8.3, 6.2, -6.1),
            Vector3::new(2.6, 8.9, 6.5),
            Vector3::new(-0.01, 0.03, 0.99),
        ] {
            let index = |cart: Vector3<f64>| {
                let f = ewald.inverse * (cart - displacement);
                (f.x.round() as i32, f.y.round() as i32, f.z.round() as i32)
            };
            let old: BTreeSet<_> = old_images
                .iter()
                .filter_map(|t| {
                    let vector = displacement + t;
                    let r = vector.norm();
                    (r > 1.0e-12 && r <= radius).then(|| index(vector))
                })
                .collect();
            let mut new = BTreeSet::new();
            visit_direct_images(&ewald, displacement, |vector, _| {
                assert!(new.insert(index(vector)), "image visited twice");
            })
            .unwrap();
            assert_eq!(
                new, old,
                "skew-cell translation range must preserve all images"
            );
        }
    }
}
