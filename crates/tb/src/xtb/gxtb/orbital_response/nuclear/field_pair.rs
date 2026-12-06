//! Fixed-population curvature of the independent-electron density matrix.

use super::{Matrix, SpinOrbitals};

pub(super) const FIELD_PAIRS: [(usize, usize); 6] =
    [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)];

impl SpinOrbitals {
    /// Return the bare field-pair density and energy-weighted density in the AO basis.
    /// Both densities hold the second effective-Hamiltonian perturbation fixed at zero.
    pub(super) fn band_field_weights(
        &self,
        fields: [Matrix; 3],
        density_mo: &[Matrix; 3],
    ) -> crate::error::Result<[(Matrix, Matrix); 6]> {
        let mut thermal =
            (self.kt > 0.0).then(|| self.field_pair_densities(fields.clone()).into_iter());
        let mut result = Vec::with_capacity(FIELD_PAIRS.len());
        for (a, b) in FIELD_PAIRS {
            // At fixed overlap the energy-weighted density is (H P + P H)/2.
            let product = |field: usize, density: usize| {
                algebra::blas::gemm_views(fields[field].view(), density_mo[density].view())
                    .map_err(|e| crate::error::Error::Linalg(e.to_string()))
            };
            let mut cross = product(a, b)?;
            if a == b {
                cross *= 2.0;
            } else {
                cross += &product(b, a)?;
            }
            let p = if let Some(curvature) = &mut thermal {
                curvature.next().expect("six field pairs")
            } else {
                // Differentiate P² = capacity P for equal-occupation blocks.
                // The commutator [H,P] fixes each occupied–virtual element.
                let product = algebra::blas::gemm_views(density_mo[a].view(), density_mo[b].view())
                    .map_err(|e| crate::error::Error::Linalg(e.to_string()))?;
                Matrix::from_shape_fn(product.dim(), |(i, j)| {
                    if self.occupation[i] == self.occupation[j] {
                        (product[[i, j]] + product[[j, i]])
                            / (self.capacity - 2.0 * self.occupation[i])
                    } else {
                        (cross[[j, i]] - cross[[i, j]]) / (self.energies[i] - self.energies[j])
                    }
                })
            };
            let w = Matrix::from_shape_fn(p.dim(), |(i, j)| {
                0.5 * ((self.energies[i] + self.energies[j]) * p[[i, j]]
                    + cross[[i, j]]
                    + cross[[j, i]])
            });
            result.push((self.to_ao(&p), self.to_ao(&w)));
        }
        Ok(result.try_into().expect("six field pairs"))
    }

    /// Apply the second Fréchet derivative of the occupation function in the MO basis.
    /// The screened perturbations include the first-order interaction potential.
    pub(super) fn field_pair_densities(&self, mut fields: [Matrix; 3]) -> [Matrix; 6] {
        let n = self.energies.len();
        let mut first = Matrix::zeros((n, n));
        for p in &self.pairs {
            let value = -p.factor.powi(2) * if p.i == p.j { 1.0 } else { 2.0 };
            first[[p.i, p.j]] = value;
            first[[p.j, p.i]] = value;
        }
        if self.slope_sum > 0.0 {
            for field in &mut fields {
                let mu = (0..n)
                    .map(|i| -first[[i, i]] / self.slope_sum * field[[i, i]])
                    .sum::<f64>();
                field.diag_mut().mapv_inplace(|v| v - mu);
            }
        }
        let second: Vec<_> = (0..n)
            .map(|i| {
                if self.kt == 0.0 {
                    0.0
                } else {
                    -first[[i, i]] * (1.0 - 2.0 * self.occupation[i] / self.capacity) / self.kt
                }
            })
            .collect();
        let mut density = FIELD_PAIRS.map(|_| Matrix::zeros((n, n)));
        // Centering the expansion cancels its linear error. The close-node error is
        // quadratic in the energy spread, while a divided difference loses one power.
        let close = self.kt * f64::EPSILON.cbrt();
        for i in 0..n {
            for j in 0..=i {
                let mut element = [0.0; 6];
                for k in 0..n {
                    let lo = j.min(k);
                    let hi = i.max(k);
                    let mid = k.clamp(j, i);
                    let span = self.energies[hi] - self.energies[lo];
                    let dd = if span <= close {
                        (second[lo] + second[mid] + second[hi]) / 6.0
                    } else {
                        (first[[mid, hi]] - first[[lo, mid]]) / span
                    };
                    for (target, (a, b)) in element.iter_mut().zip(FIELD_PAIRS) {
                        *target += dd
                            * (fields[a][[i, k]] * fields[b][[k, j]]
                                + fields[b][[i, k]] * fields[a][[k, j]]);
                    }
                }
                for (target, value) in density.iter_mut().zip(element) {
                    target[[i, j]] = value;
                    target[[j, i]] = value;
                }
            }
        }
        if self.slope_sum > 0.0 {
            // Evaluate the trace using divided differences of f'. The occupied–virtual
            // projector terms cancel analytically even when the Fermi slopes underflow.
            for (matrix, (a, b)) in density.iter_mut().zip(FIELD_PAIRS) {
                let mut trace = 0.0;
                for i in 0..n {
                    trace += second[i] * fields[a][[i, i]] * fields[b][[i, i]];
                    for j in 0..i {
                        let gap = self.energies[i] - self.energies[j];
                        let divided = if gap <= close {
                            0.5 * (second[i] + second[j])
                        } else {
                            (first[[i, i]] - first[[j, j]]) / gap
                        };
                        trace += 2.0 * divided * fields[a][[i, j]] * fields[b][[i, j]];
                    }
                }
                for i in 0..n {
                    matrix[[i, i]] += first[[i, i]] / self.slope_sum * trace;
                }
            }
        }
        density
    }
}
