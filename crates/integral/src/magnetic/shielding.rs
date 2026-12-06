use super::polynomial::{derivative, location, Linear};
use super::{axis, check_degree, cross, difference};
use crate::engine::md_eri::{hermite_components, hermite_count, HermiteCoulomb, PrimitiveEt};
use crate::math::am::{cart_components_ref, n_cart};
use crate::spherical::shell_transform_ref;
use crate::{Basis, IntegralError, Shell};
use rayon::prelude::*;

/// Columns are the nine mixed field and nuclear magnetic moment derivatives.
/// All primitive pairs in a batch use the same Hermite order.
pub struct ShieldingBatch {
    pub order: usize,
    pub primitives: Vec<[f64; 4]>,
    pub weights: Vec<[f64; 9]>,
}

pub(super) fn cart_density(
    a: &Shell,
    b: &Shell,
    ao: &[f64],
    n: usize,
    offsets: [usize; 2],
) -> Vec<f64> {
    let transform = |s: &Shell, row: usize, col: usize| {
        shell_transform_ref(s).map_or(f64::from(row == col), |m| m[row * s.n_cart() + col])
    };
    let mut out = vec![0.; a.n_cart() * b.n_cart()];
    for i in 0..a.n_func() {
        for j in 0..b.n_func() {
            let v = ao[(offsets[0] + i) * n + offsets[1] + j];
            for (u, row) in out.chunks_exact_mut(b.n_cart()).enumerate() {
                let w = v * transform(a, i, u);
                if w != 0. {
                    for (k, x) in row.iter_mut().enumerate() {
                        *x += w * transform(b, j, k);
                    }
                }
            }
        }
    }
    out
}

struct Angular {
    powers: Vec<[usize; 3]>,
    // Map a Hermite derivative on the nuclear center to a raised pair index.
    raise: Vec<[usize; 3]>,
}

fn index(l: usize, [x, y, z]: [usize; 3]) -> usize {
    let left = l - x;
    hermite_count(l) - hermite_count(left) + y * (2 * left + 3 - y) / 2 + z
}

impl Angular {
    fn new(l: usize, order: usize) -> Self {
        let powers = hermite_components(l);
        let raise = powers
            .iter()
            .map(|&p| {
                std::array::from_fn(|j| {
                    let mut q = p;
                    q[j] += 1;
                    index(order, q)
                })
            })
            .collect();
        Self { powers, raise }
    }
}

fn expand_pair(a: &Shell, b: &Shell, density: &[Vec<f64>; 4], map: &[Angular]) -> ShieldingBatch {
    let order = a.l() + b.l() + 3;
    let width = hermite_count(order);
    let mut batch = ShieldingBatch {
        order,
        primitives: Vec::new(),
        weights: Vec::new(),
    };
    let phase = std::array::from_fn::<_, 3, _>(|k| {
        Linear::about(
            cross(axis(k), difference(a.center(), b.center())).map(|x| 0.5 * x),
            b.center(),
        )
    });
    let powers = cart_components_ref(b.l());
    for (q, &beta) in b.exponents().iter().enumerate() {
        // The angular polynomial is independent of the bra primitive and the observation site.
        let mut cart: Vec<[Vec<f64>; 9]> = (0..=b.l() + 2)
            .map(|l| std::array::from_fn(|_| vec![0.; a.n_cart() * n_cart(l)]))
            .collect();
        for (j, &bp) in powers.iter().enumerate() {
            let ket = [(bp, 1.)];
            for d in 0..3 {
                let grad = derivative(&ket, beta, d);
                for k in 0..3 {
                    let mut terms = phase[k].times(&grad);
                    let slope = cross(axis(d), axis(k)).map(|x| 0.5 * x);
                    terms.extend(Linear::about(slope, [0.; 3]).times(&ket));
                    for (poly, den, sign) in
                        [(&terms, &density[0], 1.), (&grad, &density[1 + k], -1.)]
                    {
                        for &(power, factor) in poly {
                            let (l, v) = location(power);
                            for i in 0..a.n_cart() {
                                cart[l][3 * k + d][i * n_cart(l) + v] +=
                                    sign * factor * den[i * powers.len() + j];
                            }
                        }
                    }
                }
            }
        }
        for (p, &alpha) in a.exponents().iter().enumerate() {
            let mass = alpha + beta;
            let center = std::array::from_fn::<_, 3, _>(|k| {
                (alpha * a.center()[k] + beta * b.center()[k]) / mass
            });
            batch
                .primitives
                .push([center[0], center[1], center[2], mass]);
            let start = batch.weights.len();
            batch.weights.resize(start + width, [0.; 9]);
            let dest = &mut batch.weights[start..];
            for (l, channels) in cart.iter().enumerate() {
                if l + 1 < b.l() {
                    continue;
                }
                let et = PrimitiveEt::new(
                    a.l(),
                    l,
                    alpha,
                    beta,
                    a.center(),
                    b.center(),
                    a.primitive_coeff(p),
                    b.primitive_coeff(q),
                );
                let layout = &map[l];
                let mut field = vec![0.; layout.powers.len()];
                for (c, values) in channels.iter().enumerate() {
                    et.forward_into(values, &mut field);
                    let (k, d) = (c / 3, c % 3);
                    let j = (d + 1) % 3;
                    let h = (d + 2) % 3;
                    // The nuclear derivative equals minus the product-center derivative.
                    for (&value, raised) in field.iter().zip(&layout.raise) {
                        dest[raised[h]][3 * k + j] -= value;
                        dest[raised[j]][3 * k + h] += value;
                    }
                }
            }
        }
    }
    batch
}

impl Basis {
    /// Factor the induced current before evaluating the field at any nucleus.
    pub fn shielding_batches<'a>(
        &'a self,
        den: [&'a [f64]; 4],
    ) -> Result<impl Iterator<Item = ShieldingBatch> + 'a, IntegralError> {
        check_degree(self, 4)?;
        let n = self.nao();
        if let Some(d) = den.iter().find(|d| d.len() != n * n) {
            return Err(IntegralError::GammaLengthMismatch {
                expected: n * n,
                got: d.len(),
            });
        }
        let shells = self.shells();
        let offsets = self.offsets();
        let max = shells.iter().map(Shell::l).max().unwrap_or(0);
        let maps: Vec<Vec<Vec<Angular>>> = (0..=max)
            .map(|a| {
                (0..=max)
                    .map(|b| {
                        (0..=b + 2)
                            .map(|l| Angular::new(a + l, a + b + 3))
                            .collect()
                    })
                    .collect()
            })
            .collect();
        // Keep each batch bounded. This also bounds the device field tile to O(natom).
        let mut groups = vec![Vec::new(); 2 * max + 4];
        for (i, a) in shells.iter().enumerate() {
            for (j, b) in shells[..=i].iter().enumerate() {
                groups[a.l() + b.l() + 3].push((i, j));
            }
        }
        let chunks: Vec<_> = groups
            .into_iter()
            .enumerate()
            .flat_map(|(order, pairs)| {
                pairs
                    .chunks(32)
                    .map(|c| (order, c.to_vec()))
                    .collect::<Vec<_>>()
            })
            .collect();
        Ok(chunks.into_iter().map(move |(order, chunk)| {
            let mut out = ShieldingBatch {
                order,
                primitives: Vec::new(),
                weights: Vec::new(),
            };
            let partial: Vec<_> = chunk
                .par_iter()
                .map(|&(i, j)| {
                    let (a, b) = (&shells[i], &shells[j]);
                    let cart = den.map(|d| cart_density(a, b, d, n, [offsets[i], offsets[j]]));
                    let mut pair = expand_pair(a, b, &cart, &maps[a.l()][b.l()]);
                    if i != j {
                        let reverse =
                            den.map(|d| cart_density(b, a, d, n, [offsets[j], offsets[i]]));
                        let reverse = expand_pair(b, a, &reverse, &maps[b.l()][a.l()]);
                        let width = hermite_count(order);
                        // Swapping the shells preserves the exponent and product center.
                        // Combine the currents before the nuclear field recurrence.
                        for (index, values) in pair.weights.chunks_exact_mut(width).enumerate() {
                            let p = index % a.n_prim();
                            let q = index / a.n_prim();
                            let start = (p * b.n_prim() + q) * width;
                            for (dst, src) in values.iter_mut().zip(&reverse.weights[start..]) {
                                for (v, w) in dst.iter_mut().zip(src) {
                                    *v += w;
                                }
                            }
                        }
                    }
                    pair
                })
                .collect();
            for pair in partial {
                out.primitives.extend(pair.primitives);
                out.weights.extend(pair.weights);
            }
            out
        }))
    }
}

impl ShieldingBatch {
    pub fn at_nuclei(&self, sites: &[[f64; 3]]) -> Vec<[f64; 9]> {
        let kernel = HermiteCoulomb::new(self.order);
        let mut out = vec![[0.; 9]; sites.len()];
        let (mut field, mut work, mut gamma) = (Vec::new(), Vec::new(), Vec::new());
        for (p, weights) in self
            .primitives
            .iter()
            .zip(self.weights.chunks_exact(hermite_count(self.order)))
        {
            for (sites, values) in sites.chunks(4).zip(out.chunks_mut(4)) {
                let delta = std::array::from_fn(|lane| {
                    std::array::from_fn(|j| p[j] - sites[lane.min(sites.len() - 1)][j])
                });
                kernel.evaluate4_into(
                    [p[3]; 4],
                    delta,
                    [2. * std::f64::consts::PI / p[3]; 4],
                    &mut field,
                    &mut work,
                    &mut gamma,
                );
                for (f, w) in field.iter().zip(weights) {
                    for (value, &f) in values.iter_mut().zip(f) {
                        for k in 0..9 {
                            value[k] += f * w[k];
                        }
                    }
                }
            }
        }
        out
    }
}
