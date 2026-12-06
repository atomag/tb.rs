use super::polynomial::Linear;
use super::{axis, check_degree, cross, difference};
use crate::engine::md_eri::hermite_count;
use crate::engine::os::GridCoulombPair;
use crate::math::am::{cart_components, cart_index};
use crate::{shell_transform_ref, Basis, IntegralError, Shell};

type Lane = [f64; 4];
const AXES: [(usize, usize); 6] = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)];

fn address(power: [usize; 3]) -> usize {
    let l = power.iter().sum::<usize>();
    l * (l + 1) * (l + 2) / 6 + cart_index(power)
}

struct Row {
    a: usize,
    b: usize,
    terms: Vec<(usize, f64)>,
}
struct ShellMoments {
    kernel: GridCoulombPair,
    rows: Vec<Row>,
    base: usize,
    shifts: Vec<[usize; 3]>,
    phases: [Linear; 3],
}

/// Analytic first and second moments of the difference between two London phases.
/// All angular components of a shell pair share the same primitive Coulomb recurrence.
pub struct LondonMoments {
    shells: Vec<ShellMoments>,
}

impl LondonMoments {
    pub(super) fn new(
        basis: &Basis,
        pairs: impl Iterator<Item = [usize; 2]>,
    ) -> Result<Self, IntegralError> {
        check_degree(basis, 2)?;
        let mut shells = Vec::new();
        let offsets = basis.offsets();
        for [i, j] in pairs {
            let (a, b) = (&basis.shells()[i], &basis.shells()[j]);
            if a.center() == b.center() {
                continue;
            }
            let l = a.l() + b.l();
            let ab = difference(a.center(), b.center());
            let phases = std::array::from_fn(|k| {
                Linear::about(cross(axis(k), ab).map(|v| -0.5 * v), a.center())
            });
            let prim = super::eri::cosx_primitives(a, b, true);
            let kernel = GridCoulombPair::new(l + 2, 0, a.center(), b.center(), &prim);
            let shifts = (0..=l + 1)
                .flat_map(cart_components)
                .map(|p| {
                    std::array::from_fn(|k| {
                        let mut q = p;
                        q[k] += 1;
                        address(q)
                    })
                })
                .collect();
            let base = hermite_count(l);
            let ca = cart_components(a.l());
            let cb = cart_components(b.l());
            let transform = |s: &Shell, u: usize, c: usize| {
                shell_transform_ref(s).map_or(f64::from(u == c), |t| t[u * s.n_cart() + c])
            };
            let mut rows = Vec::new();
            for u in 0..a.n_func() {
                for v in 0..b.n_func() {
                    let mut coeff = vec![0.; base];
                    for (ia, &x) in ca.iter().enumerate() {
                        for (ib, &y) in cb.iter().enumerate() {
                            let scale = transform(a, u, ia) * transform(b, v, ib);
                            if scale == 0. {
                                continue;
                            }
                            let mut poly = vec![(x, scale)];
                            for k in 0..3 {
                                let factor = Linear {
                                    slope: axis(k),
                                    offset: ab[k],
                                };
                                for _ in 0..y[k] {
                                    poly = factor.times(&poly);
                                }
                            }
                            for (power, c) in poly {
                                coeff[address(power)] += c;
                            }
                        }
                    }
                    rows.push(Row {
                        a: offsets[i] + u,
                        b: offsets[j] + v,
                        terms: coeff
                            .into_iter()
                            .enumerate()
                            .filter(|&(_, c)| c != 0.)
                            .collect(),
                    });
                }
            }
            shells.push(ShellMoments {
                kernel,
                rows,
                base,
                shifts,
                phases,
            });
        }
        Ok(Self { shells })
    }

    /// The first action is Q_k f. The second result is one half of the
    /// signed grid integral of f^T Q_kl f. Reversed pair order negates Q_k.
    pub fn contract(
        &self,
        points: &[[f64; 3]],
        sign: &[f64],
        f: &[f64],
        n: usize,
    ) -> (Vec<f64>, [f64; 6]) {
        let g = points.len();
        let mut out = vec![0.; 3 * n * g];
        let mut energy = [0.; 6];
        let (mut ladder, mut theta, mut highest) = (Vec::new(), Vec::new(), Vec::new());
        let mut first = Vec::<[Lane; 3]>::new();
        let mut density = Vec::<Lane>::new();
        for shell in &self.shells {
            first.resize(shell.shifts.len(), [[0.; 4]; 3]);
            density.resize(shell.base, [0.; 4]);
            for (part, chunk) in points.chunks(4).enumerate() {
                let start = 4 * part;
                let coords = std::array::from_fn(|i| chunk[i.min(chunk.len() - 1)]);
                shell.kernel.weighted_four(
                    coords,
                    [1., 0.],
                    0.,
                    &mut ladder,
                    &mut theta,
                    &mut highest,
                );
                for (t, &inc) in shell.shifts.iter().enumerate() {
                    for k in 0..3 {
                        let (j, l) = ((k + 1) % 3, (k + 2) % 3);
                        let q = shell.phases[k];
                        first[t][k] = std::array::from_fn(|p| {
                            q.offset * theta[t][p]
                                + q.slope[j] * theta[inc[j]][p]
                                + q.slope[l] * theta[inc[l]][p]
                        });
                    }
                }
                density.fill([0.; 4]);
                for row in &shell.rows {
                    let (a, b) = (row.a * g + start, row.b * g + start);
                    let mut pair = [0.; 4];
                    for p in 0..chunk.len() {
                        pair[p] = f[a + p] * f[b + p];
                    }
                    let mut q = [[0.; 4]; 3];
                    for &(t, c) in &row.terms {
                        for p in 0..4 {
                            density[t][p] += c * pair[p];
                            for k in 0..3 {
                                q[k][p] += c * first[t][k][p];
                            }
                        }
                    }
                    for k in 0..3 {
                        for p in 0..chunk.len() {
                            out[k * n * g + a + p] += q[k][p] * f[b + p];
                            out[k * n * g + b + p] -= q[k][p] * f[a + p];
                        }
                    }
                }
                for (t, row) in density.iter().enumerate() {
                    let inc = shell.shifts[t];
                    for (axis, (k, l)) in AXES.into_iter().enumerate() {
                        let q = shell.phases[k];
                        let (a, b) = ((k + 1) % 3, (k + 2) % 3);
                        for p in 0..chunk.len() {
                            let second = q.offset * first[t][l][p]
                                + q.slope[a] * first[inc[a]][l][p]
                                + q.slope[b] * first[inc[b]][l][p];
                            energy[axis] += sign[start + p] * row[p] * second;
                        }
                    }
                }
            }
        }
        (out, energy)
    }
}
