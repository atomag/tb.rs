use super::{extent::Extent, multipole, DensityBounds, EriBuilder, Pair};
use std::ops::Range;

#[inline]
pub(super) fn schwarz(bra: f64, ket: f64, density: f64) -> f64 {
    // LinK orders neighbors by the density-weighted ket bound.
    bra * (ket * density)
}

#[derive(Debug)]
pub(super) struct Node {
    pub(super) extent: Extent,
    pub(super) reach: f64,
    pub(super) minimum_radius: f64,
    pub(super) bound: f64,
    min_rank: usize,
    max_rank: usize,
    pub(super) span: Range<usize>,
    pub(super) children: Option<[usize; 2]>,
}

#[derive(Default, Debug)]
pub(super) struct Tree {
    pub(super) nodes: Vec<Node>,
    pub(super) ranks: Vec<usize>,
    pub(super) roots: Vec<usize>,
    positions: Vec<usize>,
    leaves: Vec<usize>,
    parents: Vec<usize>,
}

impl Tree {
    pub(super) fn new(pairs: &[Pair]) -> Self {
        // Separate radial products because their penetration bound uses the
        // Gaussian interaction formula. Each extent tier has its own tree.
        let key = |rank: usize| {
            let extent = pairs[rank].extent;
            (
                extent.radial_exponent > 0.0,
                extent.gaussian_radius().log2().ceil() as i32,
            )
        };
        let mut ranks: Vec<_> = (0..pairs.len()).collect();
        ranks.sort_unstable_by_key(|&rank| key(rank));
        let mut tree = Self {
            nodes: Vec::new(),
            ranks,
            roots: Vec::new(),
            positions: vec![0; pairs.len()],
            leaves: vec![0; pairs.len()],
            parents: Vec::new(),
        };
        let mut start = 0;
        while start < pairs.len() {
            let bucket = key(tree.ranks[start]);
            let end = start + tree.ranks[start..].partition_point(|&rank| key(rank) == bucket);
            let root = tree.split(pairs, start..end);
            tree.roots.push(root);
            start = end;
        }
        for (position, &rank) in tree.ranks.iter().enumerate() {
            tree.positions[rank] = position;
        }
        tree
    }

    fn split(&mut self, pairs: &[Pair], span: Range<usize>) -> usize {
        let ranks = &mut self.ranks[span.clone()];
        let first = &pairs[ranks[0]];
        let mut extent = first.extent;
        let mut bound = first.bound;
        let mut min_rank = ranks[0];
        let mut max_rank = ranks[0];
        let mut minimum_radius = extent.gaussian_radius();
        for &rank in &ranks[1..] {
            extent = extent.union(pairs[rank].extent);
            bound = bound.max(pairs[rank].bound);
            min_rank = min_rank.min(rank);
            max_rank = max_rank.max(rank);
            minimum_radius = minimum_radius.min(pairs[rank].extent.gaussian_radius());
        }
        let children = if ranks.len() > 1 && extent.lo != extent.hi {
            let axis = (0..3)
                .max_by(|&i, &j| {
                    (extent.hi[i] - extent.lo[i]).total_cmp(&(extent.hi[j] - extent.lo[j]))
                })
                .unwrap();
            let center =
                |rank: usize| 0.5 * pairs[rank].extent.lo[axis] + 0.5 * pairs[rank].extent.hi[axis];
            let mid = ranks.len() / 2;
            ranks.select_nth_unstable_by(mid, |&a, &b| {
                center(a)
                    .total_cmp(&center(b))
                    .then(pairs[a].extent.radius.total_cmp(&pairs[b].extent.radius))
                    .then(a.cmp(&b))
            });
            let cut = span.start + mid;
            Some([
                self.split(pairs, span.start..cut),
                self.split(pairs, cut..span.end),
            ])
        } else {
            None
        };
        let id = self.nodes.len();
        self.parents.push(usize::MAX);
        if let Some(children) = children {
            for child in children {
                self.parents[child] = id;
            }
        } else {
            self.leaves[span.clone()].fill(id);
        }
        self.nodes.push(Node {
            extent,
            reach: extent.reach(),
            minimum_radius,
            bound,
            min_rank,
            max_rank,
            span,
            children,
        });
        id
    }

    pub(super) fn far(
        &self,
        pairs: &[Pair],
        builder: &EriBuilder<'_>,
        total: &[f64],
        density: &DensityBounds,
        threshold: f64,
    ) -> multipole::Far {
        multipole::build(self, pairs, builder, total, density, threshold)
    }

    pub(super) fn position(&self, p: usize) -> usize {
        self.positions[p]
    }

    pub(super) fn exclude(&self, p: usize, far: &multipole::Far, excluded: &mut Excluded) {
        excluded.spans.clear();
        if far.partners.is_empty() {
            return;
        }
        let mut node = self.leaves[self.positions[p]];
        while node != usize::MAX {
            excluded.spans.extend(
                far.partners[node]
                    .iter()
                    .map(|&partner| self.nodes[partner].span.clone()),
            );
            node = self.parents[node];
        }
        excluded.spans.sort_unstable_by_key(|span| span.start);
    }

    pub(super) fn weights(&self, pairs: &[Pair], density: &DensityBounds) -> Vec<[f64; 2]> {
        let mut weights = Vec::<[f64; 2]>::with_capacity(self.nodes.len());
        for node in &self.nodes {
            let weight = match node.children {
                Some([a, b]) => [
                    weights[a][0].max(weights[b][0]),
                    weights[a][1].max(weights[b][1]),
                ],
                None => self.ranks[node.span.clone()]
                    .iter()
                    .fold([0.0_f64; 2], |mut best, &q| {
                        let density = density.coulomb(pairs[q].shells);
                        best[0] = best[0].max(density * pairs[q].bound);
                        if density > 0.0 {
                            best[1] = best[1].max(density * pairs[q].extent.mass);
                        }
                        best
                    }),
            };
            weights.push(weight);
        }
        weights
    }

    pub(super) fn candidates(
        &self,
        ranks: Range<usize>,
        pairs: &[Pair],
        density: &DensityBounds,
        weights: &[[f64; 2]],
        threshold: f64,
        excluded: &Excluded,
        visit: impl FnMut(usize),
    ) {
        let bra = &pairs[ranks.start];
        let dp = density.coulomb(bra.shells);
        let mut query = Query {
            ranks,
            bra,
            dp,
            threshold,
            weights,
            excluded,
            visit,
        };
        for &root in &self.roots {
            self.walk(root, &mut query);
        }
    }

    fn walk(&self, id: usize, query: &mut Query<'_, impl FnMut(usize)>) {
        let node = &self.nodes[id];
        let [q_weight, mass_weight] = query.weights[id];
        if node.max_rank < query.ranks.start
            || node.min_rank >= query.ranks.end
            || query.excluded.covers(&node.span)
            || query.bra.bound * q_weight.max(node.bound * query.dp) < query.threshold
        {
            return;
        }
        let gap = query.bra.extent.inverse_gap(node.extent);
        if gap.is_finite() {
            let weighted_mass = if query.dp == 0.0 {
                mass_weight
            } else {
                mass_weight.max(node.extent.mass * query.dp)
            };
            if query.bra.extent.mass * weighted_mass * gap < query.threshold {
                return;
            }
        }
        if node.span.len() <= 8 || node.children.is_none() {
            for &q in &self.ranks[node.span.clone()] {
                if query.ranks.contains(&q) && !query.excluded.contains(self.positions[q]) {
                    (query.visit)(q);
                }
            }
        } else if let Some(children) = node.children {
            for child in children {
                self.walk(child, query);
            }
        }
    }
}

struct Query<'a, F> {
    ranks: Range<usize>,
    bra: &'a Pair,
    dp: f64,
    threshold: f64,
    weights: &'a [[f64; 2]],
    excluded: &'a Excluded,
    visit: F,
}

#[derive(Default)]
pub(super) struct Excluded {
    spans: Vec<Range<usize>>,
}

impl Excluded {
    pub(super) fn contains(&self, position: usize) -> bool {
        let end = self.spans.partition_point(|span| span.start <= position);
        end != 0 && position < self.spans[end - 1].end
    }

    fn covers(&self, span: &Range<usize>) -> bool {
        let end = self
            .spans
            .partition_point(|other| other.start <= span.start);
        end != 0 && span.end <= self.spans[end - 1].end
    }
}

pub(super) fn adjacency(pairs: &[Pair], nsh: usize) -> Vec<Vec<usize>> {
    let mut partners = vec![Vec::new(); nsh];
    for (rank, pair) in pairs.iter().enumerate() {
        let [i, j] = pair.shells;
        partners[i].push(rank);
        if i != j {
            partners[j].push(rank);
        }
    }
    partners
}

pub(super) fn neighbors(
    pairs: &[Pair],
    partners: &[Vec<usize>],
    density: &DensityBounds,
    threshold: f64,
) -> Vec<Vec<(usize, f64)>> {
    let largest: Vec<_> = partners
        .iter()
        .map(|ranks| ranks.first().map_or(0.0, |&r| pairs[r].bound))
        .collect();
    (0..partners.len())
        .map(|i| {
            let mut row: Vec<_> = (0..partners.len())
                .filter_map(|j| {
                    let weight = density.exchange(i, j);
                    let strength = largest[j] * weight;
                    (weight > 0.0 && largest[j] > 0.0 && pairs[0].bound * strength >= threshold)
                        .then_some((j, strength))
                })
                .collect();
            row.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            row
        })
        .collect()
}

pub(super) fn exchange(
    ranks: Range<usize>,
    pairs: &[Pair],
    partners: &[Vec<usize>],
    neighbors: &[Vec<(usize, f64)>],
    density: &DensityBounds,
    threshold: f64,
    mut visit: impl FnMut(usize),
) {
    let bra = &pairs[ranks.start];
    let [i, j] = bra.shells;
    for left in std::iter::once(i).chain((i != j).then_some(j)) {
        for &(right, strength) in &neighbors[left] {
            if bra.bound * strength < threshold {
                break;
            }
            let density = density.exchange(left, right);
            let row = &partners[right];
            let start = row.partition_point(|&q| q < ranks.start);
            for &q in &row[start..] {
                if q >= ranks.end || schwarz(bra.bound, pairs[q].bound, density) < threshold {
                    break;
                }
                visit(q);
            }
        }
    }
}
