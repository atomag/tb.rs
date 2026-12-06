//! Four-lane OS/HGP for ordered shell pairs through degree two and (dp|ss).

use super::{geometry, packs, DirectPairs, Transfer};
use crate::engine::os_eri::{addr, dec, lower_axis, n_addr, tri_below, E_COMP};
use std::simd::{cmp::SimdPartialOrd, f64x4 as V, num::SimdFloat, Select, StdFloat};
use std::sync::OnceLock;

const ZERO: V = V::splat(0.0);
const ONE: V = V::splat(1.0);
const STEPS: usize = 200;
const EMPTY: u8 = u8::MAX;

#[derive(Clone, Copy)]
struct Step {
    m: usize,
    axis: usize,
    side: usize,
    main: [u8; 2],
    same: [u8; 2],
    cross: u8,
    same_power: usize,
    cross_power: usize,
}

const SEED: Step = Step {
    m: 0,
    axis: 0,
    side: 0,
    main: [EMPTY; 2],
    same: [EMPTY; 2],
    cross: EMPTY,
    same_power: 0,
    cross_power: 0,
};

struct Plan {
    steps: [Step; STEPS],
    count: usize,
    outputs: [u8; 100],
}

impl Plan {
    const fn new([la, lb, lc, ld]: [usize; 4]) -> Self {
        let mut plan = Self {
            steps: [SEED; STEPS],
            count: 0,
            outputs: [EMPTY; 100],
        };
        let mut indices = [[[EMPTY; 5]; 20]; 20];
        let mut index = 0;
        let mut e = tri_below(la);
        while e < n_addr(la + lb) {
            let mut f = tri_below(lc);
            while f < n_addr(lc + ld) {
                plan.outputs[index] = plan.require(&mut indices, e, f, 0);
                index += 1;
                f += 1;
            }
            e += 1;
        }
        plan
    }

    // Follow the VRR dependencies back from the contracted HRR inputs.
    // Store each node after its inputs so the kernel evaluates it once.
    const fn require(
        &mut self,
        indices: &mut [[[u8; 5]; 20]; 20],
        e: usize,
        f: usize,
        m: usize,
    ) -> u8 {
        let index = indices[e][f][m];
        if index != EMPTY {
            return index;
        }
        let mut step = Step { m, ..SEED };
        if e != 0 || f != 0 {
            let ket = f != 0;
            let (raised, other) = if ket { (f, e) } else { (e, f) };
            let t = E_COMP[raised].0;
            let axis = lower_axis(t);
            let parent = dec(t, axis);
            let (a, b) = if ket {
                (e, addr(parent))
            } else {
                (addr(parent), f)
            };
            step.axis = axis;
            step.side = ket as usize;
            step.main = [
                self.require(indices, a, b, m),
                self.require(indices, a, b, m + 1),
            ];
            step.same_power = parent[axis];
            if step.same_power != 0 {
                let lower = addr(dec(parent, axis));
                let (a, b) = if ket { (e, lower) } else { (lower, f) };
                step.same = [
                    self.require(indices, a, b, m),
                    self.require(indices, a, b, m + 1),
                ];
            }
            let u = E_COMP[other].0;
            step.cross_power = u[axis];
            if step.cross_power != 0 {
                let lower = addr(dec(u, axis));
                step.cross = if ket {
                    self.require(indices, lower, b, m + 1)
                } else {
                    self.require(indices, a, lower, m + 1)
                };
            }
        }
        let index = self.count as u8;
        self.steps[self.count] = step;
        self.count += 1;
        indices[e][f][m] = index;
        index
    }
}

struct Recurrence<const LA: usize, const LB: usize, const LC: usize, const LD: usize>;

impl<const LA: usize, const LB: usize, const LC: usize, const LD: usize>
    Recurrence<LA, LB, LC, LD>
{
    const PLAN: Plan = Plan::new([LA, LB, LC, LD]);
}

struct Coefficients {
    shift: [[V; 3]; 2],
    center: [[V; 3]; 2],
    half: [V; 2],
    ratio: [V; 2],
    cross: V,
}

#[inline(always)]
fn evaluate<const N: usize, const W: usize>(
    plan: &Plan,
    boys: &[V],
    coef: &Coefficients,
) -> [V; W] {
    let mut values = [ZERO; N];
    // Each expansion has a constant node and constant source indices.
    macro_rules! group {
        ($base:literal; $($offset:literal),+) => {$(
            if $base + $offset < N {
                let step = plan.steps[$base + $offset];
                let side = step.side;
                let axis = step.axis;
                let value = if step.main[0] == EMPTY {
                    boys[step.m]
                } else {
                    let [a, b] = step.main.map(usize::from);
                    let mut value = coef.center[side][axis]
                        .mul_add(values[b], coef.shift[side][axis] * values[a]);
                    if step.same_power != 0 {
                        let [a, b] = step.same.map(usize::from);
                        let delta = (-coef.ratio[side]).mul_add(values[b], values[a]);
                        let factor = multiple(coef.half[side], step.same_power);
                        value = factor.mul_add(delta, value);
                    }
                    if step.cross_power != 0 {
                        let factor = multiple(coef.cross, step.cross_power);
                        value = factor.mul_add(values[usize::from(step.cross)], value);
                    }
                    value
                };
                values[$base + $offset] = value;
            }
        )+};
    }
    macro_rules! steps {
        ($($base:literal),+) => {$(
            group!($base; 0, 1, 2, 3, 4, 5, 6, 7);
        )+};
    }
    steps!(
        0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 96, 104, 112, 120, 128, 136, 144, 152, 160,
        168, 176, 184, 192
    );
    std::array::from_fn(|i| values[usize::from(plan.outputs[i])])
}

#[inline(always)]
fn multiple(value: V, power: usize) -> V {
    if power == 1 {
        value
    } else {
        V::splat(power as f64) * value
    }
}

const ORDER: usize = 4;
const TAYLOR: usize = 8;
const GRID: usize = 10;
const END: usize = 49 * GRID;
const EXP: usize = ORDER + TAYLOR + 1;
const CUT: [f64; ORDER + 1] = [35.5, 39.5, 43.0, 46.0, 49.0];
const FACT: [f64; TAYLOR + 1] = {
    let mut factors = [1.0; TAYLOR + 1];
    let mut i = 1;
    while i <= TAYLOR {
        factors[i] = factors[i - 1] / i as f64;
        i += 1;
    }
    factors
};

fn table() -> &'static [[f64; EXP + 1]] {
    static TABLE: OnceLock<Vec<[f64; EXP + 1]>> = OnceLock::new();
    TABLE.get_or_init(|| {
        (0..=END)
            .map(|i| {
                let t = i as f64 / GRID as f64;
                let mut row = [0.0; EXP + 1];
                crate::math::boys::boys_reference(EXP - 1, t, &mut row[..EXP]);
                row[EXP] = (-t).exp();
                row
            })
            .collect()
    })
}

#[inline(always)]
fn boys<const M: usize>(table: &[[f64; EXP + 1]], t: V) -> [V; M] {
    let m = M - 1;
    let far = t.simd_ge(V::splat(CUT[m]));
    let mut result = [ZERO; M];
    if !far.all() {
        let near = far.select(ZERO, t);
        let indices = (near * V::splat(GRID as f64)).round().to_array();
        let grid = indices.map(|i| i / GRID as f64);
        let delta = V::from_array(grid) - near;
        let rows = indices.map(|i| &table[i as usize]);
        let fetch = |j| V::from_array(rows.map(|row| row[j]));
        let mut top = fetch(m + TAYLOR) * V::splat(FACT[TAYLOR]);
        for k in (0..TAYLOR).rev() {
            top = top.mul_add(delta, fetch(m + k) * V::splat(FACT[k]));
        }
        result[m] = top;
        if M > 1 {
            let mut exp = V::splat(FACT[TAYLOR]);
            for k in (0..TAYLOR).rev() {
                exp = exp.mul_add(delta, V::splat(FACT[k]));
            }
            let exp = exp * fetch(EXP);
            let twice_t = near + near;
            for j in (1..M).rev() {
                result[j - 1] =
                    twice_t.mul_add(result[j], exp) * V::splat(1.0 / (2 * j - 1) as f64);
            }
        }
    }
    if far.any() {
        let inverse = ONE / far.select(t, ONE);
        let half = V::splat(0.5) * inverse;
        let mut closed = V::splat(0.5) * (V::splat(std::f64::consts::PI) * inverse).sqrt();
        result[0] = far.select(closed, result[0]);
        for j in 1..M {
            closed *= V::splat((2 * j - 1) as f64) * half;
            result[j] = far.select(closed, result[j]);
        }
    }
    result
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn contract<
    const A: usize,
    const B: usize,
    const C: usize,
    const D: usize,
    const N: usize,
    const M: usize,
    const F: usize,
    const W: usize,
    const CART_F: usize,
    const MID: usize,
    const OUT: usize,
    const KET_HRR: bool,
>(
    pairs: &DirectPairs,
    slots: &[([usize; 2], f64)],
    transfers: &[[&Transfer; 2]],
    mut publish: impl FnMut(usize, [usize; 4], &[f64]),
) {
    let table = table();
    let mut sums: [Option<[V; W]>; 4] = [None; 4];
    packs(pairs, slots, |pack| {
        let g = geometry(pairs, pack);
        let h = g.header;
        let pref = V::from_array(h.pref) * V::from_array(h.scale);
        let boys = boys::<M>(table, V::from_array(h.t)).map(|f| f * pref);
        let coef = Coefficients {
            shift: [g.pa.map(V::from_array), g.qc.map(V::from_array)],
            center: [h.wp.map(V::from_array), h.wq.map(V::from_array)],
            half: [V::from_array(g.half_p), V::from_array(g.half_q)],
            ratio: [V::from_array(h.q_over_pq), V::from_array(h.p_over_pq)],
            cross: V::from_array(h.inv_2pq),
        };
        let values = evaluate::<N, W>(&Recurrence::<A, B, C, D>::PLAN, &boys, &coef);
        let first = pack.owners[0];
        if first == pack.owners[3] {
            if let Some(sum) = &mut sums[first] {
                for (sum, value) in sum.iter_mut().zip(values) {
                    *sum += value;
                }
            } else {
                sums[first] = Some(values);
            }
        } else {
            for (lane, &owner) in pack.owners[..pack.len].iter().enumerate() {
                let sum = sums[owner].get_or_insert_with(|| [ZERO; W]);
                for (sum, value) in sum.iter_mut().zip(&values) {
                    sum[lane] += value[lane];
                }
            }
        }
    });
    let base = [tri_below(A), tri_below(C)];
    let dims = [A, B, C, D].map(cart_width);
    for (owner, sum) in sums.into_iter().take(slots.len()).enumerate() {
        if let Some(sum) = sum {
            let class = sum.map(V::reduce_sum);
            if B + D == 0 {
                publish(owner, dims, &class);
            } else {
                let [bra, ket] = transfers[owner];
                let cart = bra.apply_low::<F, CART_F, MID, OUT, KET_HRR>(ket, &class, base);
                publish(owner, dims, &cart);
            }
        }
    }
}

const fn cart_width(l: usize) -> usize {
    (l + 1) * (l + 2) / 2
}

const fn class_width(a: usize, b: usize) -> usize {
    n_addr(a + b) - tri_below(a)
}

pub(crate) fn low_class([a, b, c, d]: [usize; 4]) -> bool {
    (a + b <= 2 && c + d <= 2)
        || (a + b == 3 && a <= 2 && b <= 2 && c + d == 0)
        || (c + d == 3 && c <= 2 && d <= 2 && a + b == 0)
}

pub(crate) fn direct_low(
    pairs: &DirectPairs,
    slots: &[([usize; 2], f64)],
    shape: [usize; 4],
    transfers: &[[&Transfer; 2]],
    publish: impl FnMut(usize, [usize; 4], &[f64]),
) {
    macro_rules! call {
        ($a:literal, $b:literal, $c:literal, $d:literal) => {
            contract::<
                $a,
                $b,
                $c,
                $d,
                { Recurrence::<$a, $b, $c, $d>::PLAN.count },
                { $a + $b + $c + $d + 1 },
                { class_width($c, $d) },
                { class_width($a, $b) * class_width($c, $d) },
                { cart_width($c) * cart_width($d) },
                {
                    if $b == 0 {
                        0
                    } else {
                        cart_width($a) * cart_width($b) * class_width($c, $d)
                    }
                },
                { cart_width($a) * cart_width($b) * cart_width($c) * cart_width($d) },
                { $d != 0 },
            >(pairs, slots, transfers, publish)
        };
    }
    macro_rules! row {
        ($a:literal, $b:literal) => {
            match [shape[2], shape[3]] {
                [0, 0] => call!($a, $b, 0, 0),
                [0, 1] => call!($a, $b, 0, 1),
                [1, 0] => call!($a, $b, 1, 0),
                [1, 1] => call!($a, $b, 1, 1),
                [2, 0] => call!($a, $b, 2, 0),
                [0, 2] => call!($a, $b, 0, 2),
                _ => unreachable!("Invalid low-degree ket pair"),
            }
        };
    }
    match shape {
        [0, 0, 2, 1] => call!(0, 0, 2, 1),
        [0, 0, 1, 2] => call!(0, 0, 1, 2),
        [2, 1, 0, 0] => call!(2, 1, 0, 0),
        [1, 2, 0, 0] => call!(1, 2, 0, 0),
        [0, 0, ..] => row!(0, 0),
        [0, 1, ..] => row!(0, 1),
        [1, 0, ..] => row!(1, 0),
        [1, 1, ..] => row!(1, 1),
        [2, 0, ..] => row!(2, 0),
        [0, 2, ..] => row!(0, 2),
        _ => unreachable!("Invalid low-degree bra pair"),
    }
}
