use crate::engine::os::{self, Prim, MAX_L};
use crate::integrals::to_func_1e;
use crate::math::am::{cart_components_ref, cart_index, n_cart};
use crate::{Basis, IntegralError};
use std::collections::BTreeMap;

pub const TENSOR_AXES: [(usize, usize); 6] = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)];

/// Point charges use atomic units. Gaussian charges include omega in inverse bohr.
/// Their potential is -Z erf(omega r)/r.
#[derive(Clone, Copy)]
pub enum ChargeModel<'a> {
    Point(&'a [([f64; 3], f64)]),
    Gaussian(&'a [([f64; 3], f64, f64)]),
}

type Power = [usize; 3];
type Terms = Vec<(Power, f64)>;
fn derivative(terms: &[(Power, f64)], axis: usize, exp: f64) -> Terms {
    let mut out = Vec::with_capacity(2 * terms.len());
    for &(p, w) in terms {
        let mut up = p;
        up[axis] += 1;
        out.push((up, -2. * exp * w));
        if p[axis] > 0 {
            let mut down = p;
            down[axis] -= 1;
            out.push((down, w * p[axis] as f64));
        }
    }
    out
}

fn gradient(power: Power, exponent: f64) -> [Terms; 3] {
    std::array::from_fn(|i| derivative(&[(power, 1.)], i, exponent))
}

struct Pair<'a> {
    a: Prim,
    b: Prim,
    model: ChargeModel<'a>,
    blocks: BTreeMap<(usize, usize), Vec<f64>>,
}
impl Pair<'_> {
    fn product(&mut self, bra: &[(Power, f64)], ket: &[(Power, f64)]) -> f64 {
        let mut sum = 0.;
        for &(p, u) in bra {
            for &(q, v) in ket {
                let (l, m) = (p.iter().sum(), q.iter().sum());
                let block = self.blocks.entry((l, m)).or_insert_with(|| {
                    let a = Prim { l, ..self.a };
                    let b = Prim { l: m, ..self.b };
                    let mut block = vec![0.; n_cart(l) * n_cart(m)];
                    match self.model {
                        ChargeModel::Point(z) => os::nuclear_into(a, b, z, 1., &mut block),
                        ChargeModel::Gaussian(z) => os::nuclear_erf_into(a, b, z, 1., &mut block),
                    }
                    block
                });
                sum += u * v * block[cart_index(p) * n_cart(m) + cart_index(q)];
            }
        }
        sum
    }
}

impl Basis {
    fn nuclear_components<const N: usize>(
        &self,
        model: ChargeModel<'_>,
        degree: usize,
        parity: Option<f64>,
        eval: impl Fn(&mut Pair<'_>, Power, Power) -> [f64; N],
    ) -> Result<[Vec<f64>; N], IntegralError> {
        if let Some(s) = self.shells().iter().find(|s| s.l() + degree > MAX_L) {
            return Err(IntegralError::OperatorMomentumTooHigh {
                l: s.l(),
                degree,
                max: MAX_L,
            });
        }
        Ok(self.component_blocks(parity, |a, b| {
            let mut blocks: [Vec<f64>; N] =
                std::array::from_fn(|_| vec![0.; a.n_cart() * b.n_cart()]);
            for p in 0..a.n_prim() {
                for q in 0..b.n_prim() {
                    let mut pair = Pair {
                        a: a.prim(p),
                        b: b.prim(q),
                        model,
                        blocks: BTreeMap::new(),
                    };
                    let coef = a.primitive_coeff(p) * b.primitive_coeff(q);
                    for (u, &ap) in cart_components_ref(a.l()).iter().enumerate() {
                        for (v, &bp) in cart_components_ref(b.l()).iter().enumerate() {
                            for (block, value) in blocks.iter_mut().zip(eval(&mut pair, ap, bp)) {
                                block[u * b.n_cart() + v] += coef * value;
                            }
                        }
                    }
                }
            }
            blocks
        }))
    }
    fn component_blocks<const N: usize>(
        &self,
        parity: Option<f64>,
        build: impl Fn(&crate::Shell, &crate::Shell) -> [Vec<f64>; N],
    ) -> [Vec<f64>; N] {
        let n = self.nao();
        let off = self.offsets();
        let mut out = std::array::from_fn(|_| vec![0.; n * n]);
        for (i, a) in self.shells().iter().enumerate() {
            let count = if parity.is_some() {
                i + 1
            } else {
                self.shells().len()
            };
            for (j, b) in self.shells()[..count].iter().enumerate() {
                let blocks = build(a, b);
                for (row, cart) in out.iter_mut().zip(blocks) {
                    let block = to_func_1e(cart, a, b);
                    for u in 0..a.n_func() {
                        for v in 0..b.n_func() {
                            if parity.is_some() && i == j && v > u {
                                continue;
                            }
                            let value = if let Some(sign) = parity.filter(|_| i == j) {
                                0.5 * (block[u * b.n_func() + v] + sign * block[v * b.n_func() + u])
                            } else {
                                block[u * b.n_func() + v]
                            };
                            let (r, c) = (off[i] + u, off[j] + v);
                            row[r * n + c] = value;
                            if let Some(sign) = parity {
                                row[c * n + r] = sign * value;
                            }
                        }
                    }
                }
            }
        }
        out
    }

    /// Real antisymmetric coefficients of p cross Vp in libcint component order.
    pub fn pnucxp(&self, model: ChargeModel<'_>) -> Result<[Vec<f64>; 3], IntegralError> {
        self.nuclear_components(model, 1, Some(-1.), |pair, a, b| {
            let da = gradient(a, pair.a.exp);
            let db = gradient(b, pair.b.exp);
            std::array::from_fn(|i| {
                let (j, k) = ((i + 1) % 3, (i + 2) % 3);
                pair.product(&da[j], &db[k]) - pair.product(&da[k], &db[j])
            })
        })
    }
    /// Positive inverse-distance kernel. The physical PSO operator has imaginary part -prinvxp.
    pub fn prinvxp(&self, center: [f64; 3]) -> Result<[Vec<f64>; 3], IntegralError> {
        self.pnucxp(ChargeModel::Point(&[(center, -1.)]))
    }
    pub fn gaussian_pvp(
        &self,
        charges: &[([f64; 3], f64, f64)],
    ) -> Result<Vec<f64>, IntegralError> {
        let [w] =
            self.nuclear_components(ChargeModel::Gaussian(charges), 1, Some(1.), |pair, a, b| {
                let da = gradient(a, pair.a.exp);
                let db = gradient(b, pair.b.exp);
                [da.iter()
                    .zip(&db)
                    .map(|(left, right)| pair.product(left, right))
                    .sum()]
            })?;
        Ok(w)
    }
    /// The traceless field gradient uses second derivatives of the Hermite Coulomb
    /// integral at the observation point. Removing the trace before contraction
    /// avoids cancellation between large bra and ket derivatives for tight shells.
    pub fn spin_dipole(&self, center: [f64; 3]) -> Result<[Vec<f64>; 6], IntegralError> {
        use crate::engine::md_eri::{hermite_components, HermiteCoulomb, PrimitiveEt};
        Ok(self.component_blocks(Some(1.), |a, b| {
            let order = a.l() + b.l();
            let recurrence = HermiteCoulomb::new(order + 2);
            let powers = hermite_components(order + 2);
            let shifts: Vec<[usize; 6]> = hermite_components(order)
                .iter()
                .map(|p| {
                    TENSOR_AXES.map(|(i, j)| {
                        let mut q = *p;
                        q[i] += 1;
                        q[j] += 1;
                        powers.binary_search(&q).expect("Hermite derivative index")
                    })
                })
                .collect();
            let mut out = std::array::from_fn(|_| vec![0.; a.n_cart() * b.n_cart()]);
            for (i, &alpha) in a.exponents().iter().enumerate() {
                for (j, &beta) in b.exponents().iter().enumerate() {
                    let sum = alpha + beta;
                    let pc = std::array::from_fn(|k| {
                        (a.center()[k] - center[k]) + beta / sum * (b.center()[k] - a.center()[k])
                    });
                    let r = recurrence.evaluate(sum, pc, 2. * std::f64::consts::PI / sum);
                    let et = PrimitiveEt::new(
                        a.l(),
                        b.l(),
                        alpha,
                        beta,
                        a.center(),
                        b.center(),
                        a.primitive_coeff(i),
                        b.primitive_coeff(j),
                    );
                    for (k, block) in out.iter_mut().enumerate() {
                        let (u, v) = TENSOR_AXES[k];
                        let values = shifts
                            .iter()
                            .map(|s| {
                                if u != v {
                                    r[s[k]]
                                } else {
                                    let j = [0, 3, 5][(u + 1) % 3];
                                    let l = [0, 3, 5][(u + 2) % 3];
                                    ((r[s[k]] - r[s[j]]) + (r[s[k]] - r[s[l]])) / 3.
                                }
                            })
                            .collect::<Vec<_>>();
                        et.adjoint_accumulate(&values, block);
                    }
                }
            }
            out
        }))
    }
    /// Mixed real blocks <a | (r-C)_i / |r-C|³ ∂_j | b> for magnetic kinetic balance.
    pub fn dipole_gradient(&self, center: [f64; 3]) -> Result<[Vec<f64>; 9], IntegralError> {
        self.nuclear_components(
            ChargeModel::Point(&[(center, -1.)]),
            2,
            None,
            |pair, a, b| {
                let da = gradient(a, pair.a.exp);
                let db = gradient(b, pair.b.exp);
                std::array::from_fn(|k| {
                    let (i, j) = (k / 3, k % 3);
                    pair.product(&da[i], &db[j])
                        + pair.product(&[(a, 1.)], &derivative(&db[j], i, pair.b.exp))
                })
            },
        )
    }
    /// Common-origin gauge tensor delta_ij r.grad(V) - grad_i(V) r_j.
    pub fn gauge_tensor(
        &self,
        charges: &[([f64; 3], f64)],
        origin: [f64; 3],
    ) -> Result<[Vec<f64>; 9], IntegralError> {
        self.nuclear_components(ChargeModel::Point(charges), 2, Some(1.), |pair, a, b| {
            let da = gradient(a, pair.a.exp);
            let ket: [[(Power, f64); 2]; 3] = std::array::from_fn(|j| {
                let mut up = b;
                up[j] += 1;
                [(up, 1.), (b, pair.b.center[j] - origin[j])]
            });
            let mut g: [f64; 9] = std::array::from_fn(|k| {
                let (i, j) = (k / 3, k % 3);
                -pair.product(&da[i], &ket[j])
                    - pair.product(&[(a, 1.)], &derivative(&ket[j], i, pair.b.exp))
            });
            let trace = g[0] + g[4] + g[8];
            for (k, v) in g.iter_mut().enumerate() {
                *v = if k % 4 == 0 { trace - *v } else { -*v };
            }
            g
        })
    }
}
