//! All Cartesian center derivatives share the degree L+1 Coulomb ladder.
use super::*;
use crate::shell::Shell;

type Map = Vec<Vec<(usize, f64)>>;

struct AxisMap {
    high: Map,
    low: Map,
}

pub(crate) struct ForcePair {
    ladder: GridCoulombPair,
    exponents: Vec<[f64; 2]>,
    value: Map,
    centers: [[AxisMap; 3]; 2],
}

#[derive(Default)]
pub(crate) struct ForceScratch {
    ladder: Vec<[f64; 4]>,
    theta: [Vec<[f64; 4]>; 3],
}

impl ForcePair {
    pub(crate) fn new(shells: [&Shell; 2], primitives: &[(f64, f64, f64)]) -> Self {
        let [a, b] = shells;
        let angular = [a.l(), b.l()];
        let pair =
            |l: [usize; 2]| GridCoulombPair::new(l[0], l[1], a.center(), b.center(), primitives);
        let mut ladder = pair([a.l() + 1, b.l()]);
        let high_a = std::mem::take(&mut ladder.hrr);
        let high_b = pair([a.l(), b.l() + 1]).hrr;
        let mut transform = |map: Map| {
            ladder.hrr = map;
            ladder.na = n_cart(a.l());
            ladder.nb = n_cart(b.l());
            ladder.transform_outputs(a, b);
            std::mem::take(&mut ladder.hrr)
        };
        let value = transform(pair(angular).hrr);
        let centers = std::array::from_fn(|side| {
            let high = [&high_a, &high_b][side];
            let l = angular[side];
            let low = (l > 0).then(|| {
                let mut degrees = angular;
                degrees[side] -= 1;
                pair(degrees).hrr
            });
            std::array::from_fn(|axis| {
                let mut up = Vec::new();
                let mut down = Vec::new();
                for &ca in cart_components(a.l()) {
                    for &cb in cart_components(b.l()) {
                        let mut c = [ca, cb];
                        let power = c[side][axis];
                        c[side][axis] += 1;
                        let idx = cart_index(c[0]) * n_cart(b.l() + usize::from(side == 1))
                            + cart_index(c[1]);
                        up.push(high[idx].clone());
                        let terms = if power > 0 {
                            c[side][axis] -= 2;
                            let idx = cart_index(c[0]) * n_cart(b.l() - usize::from(side == 1))
                                + cart_index(c[1]);
                            low.as_ref().unwrap()[idx]
                                .iter()
                                .map(|&(t, h)| (t, -(power as f64) * h))
                                .collect()
                        } else {
                            Vec::new()
                        };
                        down.push(terms);
                    }
                }
                AxisMap {
                    high: transform(up),
                    low: transform(down),
                }
            })
        });
        Self {
            ladder,
            exponents: primitives
                .iter()
                .map(|&(a, b, _)| [2. * a, 2. * b])
                .collect(),
            value,
            centers,
        }
    }

    /// Bound the four-point scratch and the construction of one streamed pair.
    pub(crate) fn workspace(shells: &[Shell]) -> (usize, usize) {
        let l = shells.iter().map(Shell::l).max().unwrap_or(0);
        let primitives = shells.iter().map(Shell::n_prim).max().unwrap_or(0).pow(2);
        let degree = 2 * l + 1;
        let triples = (degree + 1) * (degree + 2) * (degree + 3) / 6;
        let ladder = triples * (degree + 4) / 4;
        let scratch = (ladder + 3 * triples) * std::mem::size_of::<[f64; 4]>();
        // Thirteen final HRR maps and six temporary maps cover both centers,
        // the shifted shells and spherical projection. Vec growth can double capacity.
        let row = std::mem::size_of::<Vec<(usize, f64)>>()
            + 2 * triples * std::mem::size_of::<(usize, f64)>();
        let map = 2 * n_cart(l + 1) * n_cart(l) * row;
        let tables = triples * (2 * std::mem::size_of::<VrrStep>() + 128);
        let primitive_bytes = primitives
            * (2 * std::mem::size_of::<(f64, f64, Vec3, Vec3, f64)>()
                + std::mem::size_of::<(f64, f64, f64)>()
                + 16);
        (
            scratch,
            19 * map + tables + primitive_bytes + std::mem::size_of::<Self>(),
        )
    }

    pub(crate) fn storage_bytes(&self) -> usize {
        let map_bytes = |m: &Map| {
            m.capacity() * std::mem::size_of::<Vec<(usize, f64)>>()
                + m.iter()
                    .map(|v| v.capacity() * std::mem::size_of::<(usize, f64)>())
                    .sum::<usize>()
        };
        self.ladder.storage_bytes()
            + self.exponents.capacity() * 16
            + map_bytes(&self.value)
            + self
                .centers
                .iter()
                .flatten()
                .map(|v| map_bytes(&v.high) + map_bytes(&v.low))
                .sum::<usize>()
    }

    pub(crate) fn evaluate(
        &self,
        points: [Vec3; 4],
        weights: [f64; 2],
        omega: f64,
        s: &mut ForceScratch,
    ) {
        s.ladder.resize(self.ladder.ladder_len, [0.; 4]);
        for t in &mut s.theta {
            t.resize(self.ladder.ladder_offs.len(), [0.; 4]);
            t.fill([0.; 4]);
        }
        for (prim, &[alpha, beta]) in self.exponents.iter().enumerate() {
            self.ladder
                .primitive_four(prim, points, weights, omega, &mut s.ladder);
            for (t, &off) in self.ladder.ladder_offs.iter().enumerate() {
                let v = s.ladder[off];
                for k in 0..4 {
                    s.theta[0][t][k] += v[k];
                    s.theta[1][t][k] += alpha * v[k];
                    s.theta[2][t][k] += beta * v[k];
                }
            }
        }
    }

    #[cfg(feature = "pcm")]
    pub(crate) fn evaluate_erf(&self, points: [Vec3; 4], omegas: [f64; 4], s: &mut ForceScratch) {
        s.ladder.resize(self.ladder.ladder_len, [0.; 4]);
        for t in &mut s.theta {
            t.resize(self.ladder.ladder_offs.len(), [0.; 4]);
            t.fill([0.; 4]);
        }
        for (prim, &[alpha, beta]) in self.exponents.iter().enumerate() {
            self.ladder
                .primitive_four_erf(prim, points, omegas, &mut s.ladder);
            for (t, &off) in self.ladder.ladder_offs.iter().enumerate() {
                let v = s.ladder[off];
                for k in 0..4 {
                    s.theta[0][t][k] += v[k];
                    s.theta[1][t][k] += alpha * v[k];
                    s.theta[2][t][k] += beta * v[k];
                }
            }
        }
    }

    pub(crate) fn value(&self, component: usize, s: &ForceScratch) -> [f64; 4] {
        apply(&self.value[component], &s.theta[0], [0.; 4])
    }

    pub(crate) fn derivative(
        &self,
        side: usize,
        axis: usize,
        component: usize,
        s: &ForceScratch,
    ) -> [f64; 4] {
        let map = &self.centers[side][axis];
        apply(
            &map.low[component],
            &s.theta[0],
            apply(&map.high[component], &s.theta[1 + side], [0.; 4]),
        )
    }
}

#[inline]
fn apply(map: &[(usize, f64)], theta: &[[f64; 4]], mut out: [f64; 4]) -> [f64; 4] {
    for &(t, h) in map {
        for (slot, v) in out.iter_mut().zip(theta[t]) {
            *slot += h * v;
        }
    }
    out
}
