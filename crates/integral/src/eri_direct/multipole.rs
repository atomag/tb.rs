//! Mutual far-field Coulomb interactions of contracted AO products.

use super::{
    screen::{Node, Tree},
    DensityBounds, EriBuilder, Pair,
};
use crate::multipole::{
    inverse_distance_taylor, moment_index, shell_pair_multipole_moments, CartesianMomentLayout,
};

const ORDER: usize = 10;
// Widening the envelope from p/2 to p/4 increases its mass by 2^(3/2).
const TAIL: f64 = 1.36e-24;

#[derive(Default)]
pub(super) struct Far {
    pub(super) partners: Vec<Vec<usize>>,
    pub(super) node_pairs: usize,
    pub(super) shell_quartets: usize,
    entries: Vec<(usize, f64)>,
}

impl Far {
    pub(super) fn publish(self, matrix: &mut [f64]) {
        for (entry, value) in self.entries {
            matrix[entry] += value;
        }
    }
}

fn difference(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|i| a[i] - b[i])
}

#[derive(Clone, Copy, Default)]
struct Weight {
    charge: f64,
    peak: f64,
    schwarz: f64,
}

fn possible(a: &Node, b: &Node) -> bool {
    let longest = (0..3)
        .map(|i| {
            (a.extent.hi[i] - b.extent.lo[i])
                .abs()
                .max((b.extent.hi[i] - a.extent.lo[i]).abs())
        })
        .fold(0.0_f64, f64::hypot);
    longest > 2.0 * (a.minimum_radius + b.minimum_radius)
}

fn admissible(a: &Node, b: &Node, wa: Weight, wb: Weight, per_pair: f64) -> bool {
    let distance = difference(a.extent.center(), b.extent.center())
        .into_iter()
        .fold(0.0_f64, f64::hypot);
    let separation = a.reach + b.reach;
    if !(distance > 2.0 * separation && distance.is_finite()) {
        return false;
    }
    let pa = a.extent.radial_exponent;
    let pb = b.extent.radial_exponent;
    if pa > 0.0 && pb > 0.0 {
        // A radial Gaussian has the same harmonic moments as a point charge.
        // Its penetration error is erfc(sqrt(rho) * R) / R per unit charge.
        let radius = a.extent.box_radius() + b.extent.box_radius();
        let gap = distance - radius;
        let rho = pa.min(pb) / (1.0 + pa.min(pb) / pa.max(pb));
        let remainder =
            ((radius / distance).powi(ORDER as i32 + 1) + (-rho * gap * gap).exp()) / gap;
        return a.extent.mass * wb.charge * remainder <= 0.5 * per_pair * b.span.len() as f64
            && b.extent.mass * wa.charge * remainder <= 0.5 * per_pair * a.span.len() as f64;
    }
    let radius = a.extent.box_radius() + b.extent.box_radius() + a.extent.radius + b.extent.radius;
    if distance <= 2.0 * radius {
        return false;
    }
    let gap = distance - radius;
    let ratio = radius / distance;
    let remainder = (ratio.powi(ORDER as i32 + 1) + 2.0 * TAIL) / gap;
    let bounded = |target: &Node, source: Weight, count: usize| {
        // The charge term bounds the Legendre remainder and the truncated
        // expansion on the Gaussian tails. The peak term bounds the exact
        // Coulomb integral over the same tails.
        let tails = TAIL * (target.extent.mass * source.peak + target.extent.peak * source.charge);
        let error = target.extent.mass * source.charge * remainder + tails;
        error.is_finite() && error <= 0.5 * per_pair * count as f64
    };
    bounded(a, wb, b.span.len()) && bounded(b, wa, a.span.len())
}

struct Partition<'a> {
    nodes: &'a [Node],
    weight: &'a [Weight],
    per_pair: f64,
    threshold: f64,
    interactions: Vec<[usize; 2]>,
}

impl Partition<'_> {
    fn visit(&mut self, a: usize, b: usize) {
        let (left, right) = (&self.nodes[a], &self.nodes[b]);
        // Reject the same inactive blocks as the exact Coulomb traversal.
        if (left.bound * self.weight[b].schwarz).max(right.bound * self.weight[a].schwarz)
            < self.threshold
        {
            return;
        }
        if !possible(left, right) {
            return;
        }
        if self.weight[a].charge == 0.0 && self.weight[b].charge == 0.0 {
            return;
        }
        if a == b {
            if let Some([lo, hi]) = left.children {
                self.visit(lo, lo);
                self.visit(lo, hi);
                self.visit(hi, hi);
            }
            return;
        }
        if admissible(left, right, self.weight[a], self.weight[b], self.per_pair) {
            self.interactions.push([a, b]);
            return;
        }
        if let Some(children) = left
            .children
            .filter(|_| right.children.is_none() || left.reach >= right.reach)
        {
            for child in children {
                self.visit(child, b);
            }
        } else if let Some(children) = right.children {
            for child in children {
                self.visit(a, child);
            }
        }
    }
}

struct Expansion<'a, 'b> {
    tree: &'a Tree,
    pairs: &'a [Pair],
    builder: &'a EriBuilder<'b>,
    total: &'a [f64],
    layout: CartesianMomentLayout,
    moments: Vec<Option<Vec<f64>>>,
    local: Vec<Option<Vec<f64>>>,
}

impl Expansion<'_, '_> {
    fn product_moments(&self, p: usize) -> &[f64] {
        let pair = &self.pairs[p];
        let [i, j] = pair.shells;
        pair.moments.get_or_init(|| {
            static MONOPOLE: std::sync::OnceLock<CartesianMomentLayout> =
                std::sync::OnceLock::new();
            let layout = if pair.extent.point() {
                MONOPOLE.get_or_init(|| CartesianMomentLayout::new(0))
            } else {
                &self.layout
            };
            shell_pair_multipole_moments(
                &self.builder.shells[i],
                &self.builder.shells[j],
                layout,
                pair.extent.center(),
            )
        })
    }

    fn aos(&self, p: usize) -> impl Iterator<Item = (usize, usize)> + use<> {
        let [i, j] = self.pairs[p].shells;
        let plan = self.builder.plan;
        let (a, b) = (plan.offs[i], plan.offs[j]);
        let (na, nb) = (plan.nfunc[i], plan.nfunc[j]);
        (a..a + na).flat_map(move |u| (b..b + nb).map(move |v| (u, v)))
    }

    fn upward(&mut self, id: usize) {
        if self.moments[id].is_some() {
            return;
        }
        let node = &self.tree.nodes[id];
        let center = node.extent.center();
        let mut result = vec![0.0; self.layout.len()];
        if let Some(children) = node.children {
            for child in children {
                self.upward(child);
                let shift = difference(self.tree.nodes[child].extent.center(), center);
                let source = self.moments[child].as_ref().unwrap();
                add_moments(&self.layout, source, shift, &mut result);
            }
        } else {
            let n = self.builder.nao;
            let mut row = vec![0.0; self.layout.len()];
            for &p in &self.tree.ranks[node.span.clone()] {
                let [i, j] = self.pairs[p].shells;
                row.fill(0.0);
                let point = self.pairs[p].extent.point();
                let width = if point { 1 } else { row.len() };
                for ((a, b), moments) in
                    self.aos(p).zip(self.product_moments(p).chunks_exact(width))
                {
                    let density = if i == j {
                        self.total[a * n + b]
                    } else {
                        self.total[a * n + b] + self.total[b * n + a]
                    };
                    for (out, &moment) in row[..width].iter_mut().zip(moments) {
                        *out = density.mul_add(moment, *out);
                    }
                }
                add_moments(
                    &self.layout,
                    &row,
                    difference(self.pairs[p].extent.center(), center),
                    &mut result,
                );
            }
        }
        self.moments[id] = Some(result);
    }

    fn mutual(&mut self, a: usize, b: usize) {
        self.upward(a);
        self.upward(b);
        let delta = difference(
            self.tree.nodes[b].extent.center(),
            self.tree.nodes[a].extent.center(),
        );
        let points = [a, b].map(|id| self.tree.nodes[id].extent.point());
        let left = self.moments[a].as_ref().unwrap();
        let right = self.moments[b].as_ref().unwrap();
        let (lo, hi) = if a < b { (a, b) } else { (b, a) };
        let (before, after) = self.local.split_at_mut(hi);
        let (l, r) = (&mut before[lo], &mut after[0]);
        let (l, r) = if a < b { (l, r) } else { (r, l) };
        let l = l.get_or_insert_with(|| vec![0.0; self.layout.len()]);
        let r = r.get_or_insert_with(|| vec![0.0; self.layout.len()]);
        if points == [true; 2] {
            let inverse = delta.into_iter().fold(0.0_f64, f64::hypot).recip();
            l[0] = inverse.mul_add(right[0], l[0]);
            r[0] = inverse.mul_add(left[0], r[0]);
            return;
        }
        let taylor = inverse_distance_taylor(&self.layout, delta);
        let widths = points.map(|point| if point { 1 } else { self.layout.len() });
        for (a, &i) in self.layout.indices()[..widths[0]].iter().enumerate() {
            let order = i.iter().sum::<usize>();
            let sign = if order % 2 == 0 { 1.0 } else { -1.0 };
            for (b, &j) in self.layout.indices()[..widths[1]].iter().enumerate() {
                if order + j.iter().sum::<usize>() > ORDER {
                    break;
                }
                let sum = std::array::from_fn(|k| i[k] + j[k]);
                let factor =
                    sign * binomial(sum[0], i[0]) * binomial(sum[1], i[1]) * binomial(sum[2], i[2]);
                let value = factor * taylor[moment_index(sum)];
                l[a] = value.mul_add(right[b], l[a]);
                r[b] = value.mul_add(left[a], r[b]);
            }
        }
    }

    fn downward(&mut self) -> Vec<(usize, f64)> {
        let n = self.builder.nao;
        let mut entries = Vec::new();
        for id in (0..self.tree.nodes.len()).rev() {
            let Some(local) = self.local[id].take() else {
                continue;
            };
            let node = &self.tree.nodes[id];
            let center = node.extent.center();
            if let Some(children) = node.children {
                for child in children {
                    let target =
                        self.local[child].get_or_insert_with(|| vec![0.0; self.layout.len()]);
                    shift_local(
                        &self.layout,
                        &local,
                        difference(self.tree.nodes[child].extent.center(), center),
                        target,
                    );
                }
            } else {
                let mut coefficients = vec![0.0; self.layout.len()];
                for &p in &self.tree.ranks[node.span.clone()] {
                    coefficients.fill(0.0);
                    shift_local(
                        &self.layout,
                        &local,
                        difference(self.pairs[p].extent.center(), center),
                        &mut coefficients,
                    );
                    let width = if self.pairs[p].extent.point() {
                        1
                    } else {
                        coefficients.len()
                    };
                    for ((a, b), moment) in
                        self.aos(p).zip(self.product_moments(p).chunks_exact(width))
                    {
                        let [i, j] = self.pairs[p].shells;
                        if i == j && a < b {
                            continue;
                        }
                        let value: f64 = coefficients.iter().zip(moment).map(|(c, m)| c * m).sum();
                        entries.push((a * n + b, value));
                        if a != b {
                            entries.push((b * n + a, value));
                        }
                    }
                }
            }
        }
        entries
    }
}

fn add_moments(layout: &CartesianMomentLayout, source: &[f64], shift: [f64; 3], out: &mut [f64]) {
    if shift == [0.0; 3] {
        for (out, &value) in out.iter_mut().zip(source) {
            *out += value;
        }
    } else {
        for (out, value) in out.iter_mut().zip(layout.translate(source, shift)) {
            *out += value;
        }
    }
}

fn binomial(n: usize, k: usize) -> f64 {
    (0..k.min(n - k)).fold(1.0, |v, a| v * (n - a) as f64 / (a + 1) as f64)
}

fn shift_local(layout: &CartesianMomentLayout, local: &[f64], shift: [f64; 3], target: &mut [f64]) {
    if shift == [0.0; 3] {
        for (target, &coefficient) in target.iter_mut().zip(local) {
            *target += coefficient;
        }
        return;
    }
    let powers = shift.map(|x| {
        let mut power = [1.0; ORDER + 1];
        for i in 1..=ORDER {
            power[i] = power[i - 1] * x;
        }
        power
    });
    for (&[a, b, c], &coefficient) in layout.indices().iter().zip(local) {
        for x in 0..=a {
            for y in 0..=b {
                for z in 0..=c {
                    let factor = binomial(a, x)
                        * powers[0][a - x]
                        * binomial(b, y)
                        * powers[1][b - y]
                        * binomial(c, z)
                        * powers[2][c - z];
                    let value = &mut target[moment_index([x, y, z])];
                    *value = coefficient.mul_add(factor, *value);
                }
            }
        }
    }
}

pub(super) fn build(
    tree: &Tree,
    pairs: &[Pair],
    builder: &EriBuilder<'_>,
    total: &[f64],
    density: &DensityBounds,
    threshold: f64,
) -> Far {
    if threshold == 0.0
        || !tree.roots.iter().enumerate().any(|(i, &a)| {
            tree.roots[i..]
                .iter()
                .any(|&b| possible(&tree.nodes[a], &tree.nodes[b]))
        })
    {
        return Far::default();
    }
    let mut weight = Vec::<Weight>::with_capacity(tree.nodes.len());
    for node in &tree.nodes {
        let value = if let Some([a, b]) = node.children {
            Weight {
                charge: weight[a].charge + weight[b].charge,
                peak: weight[a].peak + weight[b].peak,
                schwarz: weight[a].schwarz.max(weight[b].schwarz),
            }
        } else {
            tree.ranks[node.span.clone()]
                .iter()
                .fold(Weight::default(), |mut w, &p| {
                    let pair = &pairs[p];
                    let [i, j] = pair.shells;
                    let dmax = density.coulomb(pair.shells);
                    let d = dmax * (builder.plan.nfunc[i] * builder.plan.nfunc[j]) as f64;
                    if d > 0.0 {
                        w.charge += pair.extent.mass * d;
                        w.peak += pair.extent.peak * d;
                        w.schwarz = w.schwarz.max(dmax * pair.bound);
                    }
                    w
                })
        };
        weight.push(value);
    }
    let mut partition = Partition {
        nodes: &tree.nodes,
        weight: &weight,
        per_pair: 2e-13 / pairs.len() as f64,
        threshold,
        interactions: Vec::new(),
    };
    for (i, &a) in tree.roots.iter().enumerate() {
        for &b in &tree.roots[i..] {
            partition.visit(a, b);
        }
    }
    if partition.interactions.is_empty() {
        return Far::default();
    }
    let mut partners = vec![Vec::new(); tree.nodes.len()];
    let mut expansion = Expansion {
        tree,
        pairs,
        builder,
        total,
        layout: CartesianMomentLayout::new(ORDER),
        moments: vec![None; tree.nodes.len()],
        local: vec![None; tree.nodes.len()],
    };
    let node_pairs = partition.interactions.len();
    let mut shell_quartets = 0;
    for [a, b] in partition.interactions {
        partners[a].push(b);
        partners[b].push(a);
        shell_quartets += tree.nodes[a].span.len() * tree.nodes[b].span.len();
        expansion.mutual(a, b);
    }
    Far {
        partners,
        node_pairs,
        shell_quartets,
        entries: expansion.downward(),
    }
}
