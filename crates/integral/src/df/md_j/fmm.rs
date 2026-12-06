//! One factorization of the far Coulomb operator. The reverse pass applies its transpose.
use super::spans::{SpanBuilder, Spans};
use super::tree::{interaction, Bounds, Far, Tree};
use super::{hermite_components, hermite_count, AuxGroup, Group, HermiteAxis, Location};
use crate::multipole::{inverse_distance_taylor, moment_index, CartesianMomentLayout};
use std::collections::BTreeMap;

pub(super) fn factorial(n: usize) -> f64 {
    (1..=n).fold(1., |x, i| x * i as f64)
}
pub(super) fn gaussian_mass(a: f64) -> f64 {
    let v = std::f64::consts::PI / a;
    v * v.sqrt()
}
fn shift(a: [usize; 3], b: [usize; 3], delta: [f64; 3]) -> f64 {
    let mut w = 1.;
    for k in 0..3 {
        if a[k] > b[k] {
            return 0.;
        }
        let n = b[k] - a[k];
        if n > 0 {
            w *= delta[k].powi(n as i32) / factorial(n);
        }
    }
    w
}
fn delta(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|k| a[k] - b[k])
}

#[derive(Debug)]
struct Entry {
    src: usize,
    dst: usize,
    w: f64,
}
#[derive(Clone, Copy, Default)]
struct MomentBlock {
    offset: usize,
    pattern: usize,
}
#[derive(Default, Debug)]
struct Side {
    lift: Vec<Entry>,
    upward: Vec<Entry>,
    width: usize,
}
impl Side {
    fn prepare(
        tree: &Tree,
        mut degrees: Vec<Option<usize>>,
        sign: f64,
        mut lift: impl FnMut(&mut Vec<Entry>, usize, usize, [f64; 3], &[[usize; 3]]),
    ) -> (Self, Vec<MomentBlock>, Vec<Vec<usize>>) {
        let mut active = vec![false; degrees.len()];
        let mut assemble = vec![false; degrees.len()];
        for (id, n) in tree.nodes.iter().enumerate() {
            let used = n
                .children
                .is_some_and(|kids| kids.into_iter().any(|c| active[c]));
            assemble[id] = n.children.is_none() || (n.radius == 0. && !used);
            active[id] = used || degrees[id].is_some();
        }
        for (id, n) in tree.nodes.iter().enumerate().rev() {
            if assemble[id] {
                continue;
            }
            if let (Some(p), Some(kids)) = (degrees[id], n.children) {
                for c in kids {
                    let needed = if tree.nodes[c].radius == 0. {
                        p.min(tree.nodes[c].bounds.order)
                    } else {
                        p
                    };
                    degrees[c] = Some(degrees[c].map_or(needed, |old| old.max(needed)));
                }
            }
        }
        let mut side = Self::default();
        let mut nodes = vec![MomentBlock::default(); degrees.len()];
        let mut patterns = Vec::<Vec<usize>>::new();
        let mut pattern_ids = BTreeMap::new();
        let mut leaf = Vec::<Entry>::new();
        let max = degrees.iter().flatten().copied().max().unwrap_or(0);
        let layout = CartesianMomentLayout::new(max);
        for (id, n) in tree.nodes.iter().enumerate() {
            let Some(p) = degrees[id] else { continue };
            let dest = side.width;
            let targets = &layout.indices()[..hermite_count(p)];
            let mut present = vec![false; targets.len()];
            side.width += targets.len();
            if let Some(kids) = n.children.filter(|_| !assemble[id]) {
                for child in kids {
                    let d = delta(tree.nodes[child].center, n.center).map(|x| x * sign);
                    let child = nodes[child];
                    for (j, &target) in targets.iter().enumerate() {
                        for &i in &patterns[child.pattern] {
                            if i >= targets.len() {
                                break;
                            }
                            let w = shift(targets[i], target, d);
                            if w != 0. {
                                present[j] = true;
                                side.upward.push(Entry {
                                    src: child.offset + i,
                                    dst: dest + j,
                                    w,
                                });
                            }
                        }
                    }
                }
            } else {
                for &item in &tree.order[n.span.clone()] {
                    lift(&mut leaf, item, dest, n.center, targets);
                }
                leaf.sort_unstable_by_key(|e| (e.dst, e.src));
                leaf.dedup_by(|a, b| {
                    if (a.src, a.dst) == (b.src, b.dst) {
                        b.w += a.w;
                        true
                    } else {
                        false
                    }
                });
                for e in leaf.drain(..).filter(|e| e.w != 0.) {
                    present[e.dst - dest] = true;
                    side.lift.push(e);
                }
            }
            let pattern: Vec<_> = present
                .into_iter()
                .enumerate()
                .filter_map(|(i, on)| on.then_some(i))
                .collect();
            let next = patterns.len();
            let slot = *pattern_ids.entry(pattern.clone()).or_insert(next);
            if slot == next {
                patterns.push(pattern);
            }
            nodes[id] = MomentBlock {
                offset: dest,
                pattern: slot,
            };
        }
        (side, nodes, patterns)
    }
    fn bytes(&self) -> usize {
        (self.lift.capacity() + self.upward.capacity()) * size_of::<Entry>()
    }
}

fn pair_lift(
    out: &mut Vec<Entry>,
    pair: &Group,
    row: usize,
    origin: [f64; 3],
    exponent: f64,
    axes: &[HermiteAxis],
    offset: usize,
    center: [f64; 3],
    targets: &[[usize; 3]],
) {
    let [i, j] = pair.shells;
    let stride = axes[i].cart * axes[j].cart;
    let powers = hermite_components(pair.order);
    let mut field = vec![0.; powers.len()];
    let mut cart = vec![0.; stride];
    for (k, &target) in targets.iter().enumerate() {
        cart.fill(0.);
        {
            let pp = &pair.primitives[row];
            let mass = gaussian_mass(exponent);
            let displacement = delta(origin, center);
            for (v, &src) in field.iter_mut().zip(&powers) {
                *v = mass * shift(src, target, displacement);
            }
            pp.transform.adjoint_accumulate(&field, &mut cart);
        }
        let mut row = BTreeMap::<usize, f64>::new();
        axes[pair.shells[0]].visit_pair(&axes[pair.shells[1]], |ao, c, w| {
            *row.entry(ao).or_default() += cart[c] * w
        });
        for (src, w) in row {
            if w != 0. {
                out.push(Entry {
                    src,
                    dst: offset + k,
                    w,
                });
            }
        }
    }
}
fn aux_lift(
    out: &mut Vec<Entry>,
    shell: &AuxGroup,
    powers: &[[usize; 3]],
    offset: usize,
    center: [f64; 3],
    targets: &[[usize; 3]],
) {
    for (k, &target) in targets.iter().enumerate() {
        let mut row = BTreeMap::<usize, f64>::new();
        for p in &shell.primitives {
            let mass = gaussian_mass(p.gaussian_exponent());
            for t in &p.transform {
                let w = mass * shift(powers[t.component], target, delta(center, shell.center));
                *row.entry(shell.ao + t.ao).or_default() += w * t.weight;
            }
        }
        for (src, w) in row {
            if w != 0. {
                out.push(Entry {
                    src,
                    dst: offset + k,
                    w,
                });
            }
        }
    }
}

/// Direct rectangles use spatial spans. The leaf lists share equal auxiliary rank intervals.
#[derive(Default, Debug)]
pub(super) struct Near {
    pub(super) shells: Vec<[Spans; 2]>,
    pub(super) points: Vec<Vec<usize>>,
}
#[derive(Clone, Copy, PartialEq)]
enum Cover {
    Empty,
    Direct,
    Split,
}

#[derive(Default)]
struct Frame {
    unresolved: Vec<usize>,
    rectangles: Vec<usize>,
}

struct Partition<'a> {
    left: &'a Tree,
    right: &'a Tree,
    tau: f64,
    active: [Vec<u64>; 2],
    masks: BTreeMap<[Spans; 2], usize>,
    owners: Vec<usize>,
    frames: Vec<Frame>,
    point_ids: BTreeMap<usize, usize>,
    degrees: [Vec<Option<usize>>; 2],
    far: Vec<(usize, usize, usize)>,
}
impl Partition<'_> {
    fn classify(&mut self, l: usize, r: usize, frame: &mut Frame) -> Cover {
        let a = &self.left.nodes[l];
        let b = &self.right.nodes[r];
        if a.bounds.ranks[1] <= b.bounds.ranks[0] {
            return Cover::Empty;
        }
        let paid = [self.degrees[0][l], self.degrees[1][r]];
        match interaction(a, b, self.tau, paid) {
            Some(Far::Translation(p)) => {
                for (side, id, n) in [(0, l, a), (1, r, b)] {
                    let order = if n.radius == 0. {
                        p.min(n.bounds.order)
                    } else {
                        p
                    };
                    self.degrees[side][id] = Some(paid[side].map_or(order, |old| old.max(order)));
                }
                self.far.push((l, r, p));
                return Cover::Split;
            }
            Some(Far::Point) => {
                let next = self.point_ids.len();
                let proxy = *self.point_ids.entry(r).or_insert(next);
                frame.rectangles.push(self.right.nodes.len() + proxy);
                return Cover::Split;
            }
            None => (),
        }
        if a.children.is_some()
            && (b.children.is_none()
                || (a.radius >= b.radius && (b.radius != 0. || b.bounds.class.is_some())))
        {
            frame.unresolved.push(r);
            return Cover::Split;
        }
        let Some(children) = b.children else {
            return Cover::Direct;
        };
        let coverage = children.map(|y| self.classify(l, y, frame));
        if coverage.contains(&Cover::Split) {
            for (y, c) in children.into_iter().zip(coverage) {
                if c == Cover::Direct {
                    frame.rectangles.push(y);
                }
            }
            Cover::Split
        } else if coverage.contains(&Cover::Direct) {
            // The direct kernel enforces the primitive cutoff for each SIMD lane.
            Cover::Direct
        } else {
            Cover::Empty
        }
    }

    // Descendants share the active rectangles. Each endpoint changes the membership bits once.
    fn toggle(&mut self, rectangles: &[usize]) {
        for &r in rectangles {
            if r < self.right.nodes.len() {
                for &rank in &self.right.order[self.right.nodes[r].span.clone()] {
                    self.active[0][rank / 64] ^= 1 << (rank % 64);
                }
            } else {
                let point = r - self.right.nodes.len();
                self.active[1][point / 64] ^= 1 << (point % 64);
            }
        }
    }

    fn visit(&mut self, l: usize, pending: &[usize]) {
        let mut frame = self.frames.pop().unwrap_or_default();
        for &r in pending {
            if self.classify(l, r, &mut frame) == Cover::Direct {
                frame.rectangles.push(r)
            }
        }
        self.toggle(&frame.rectangles);
        let node = &self.left.nodes[l];
        if frame.unresolved.is_empty() {
            let mask = [
                Spans::from_words(&self.active[0], 0),
                Spans::from_words(
                    &self.active[1][..self.point_ids.len().div_ceil(64)],
                    self.right.order.len(),
                ),
            ];
            let next = self.masks.len();
            let slot = *self.masks.entry(mask).or_insert(next);
            for &i in &self.left.order[node.span.clone()] {
                self.owners[i] = slot;
            }
        } else {
            for child in node.children.expect("unresolved source subdivision") {
                self.visit(child, &frame.unresolved);
            }
        }
        self.toggle(&frame.rectangles);
        frame.rectangles.clear();
        frame.unresolved.clear();
        self.frames.push(frame);
    }
}

#[derive(Debug)]
struct Translation {
    left: usize,
    right: usize,
    layout: usize,
    kernel: usize,
}

pub(super) fn kernel_bytes(degree: usize) -> usize {
    // Both orientations refer to one translation and one derivative vector.
    size_of::<Translation>() + 2 * size_of::<usize>() + hermite_count(degree) * size_of::<f64>()
}
#[derive(Default, Debug)]
pub(super) struct Fmm {
    left: Side,
    right: Side,
    edges: Vec<Translation>,
    kernels: Vec<Box<[f64]>>,
    by_destination: [Vec<usize>; 2],
    layouts: Vec<Vec<[usize; 3]>>,
}
impl Fmm {
    pub(super) fn new(
        pairs: &[Group],
        locations: &[Location],
        axes: &[HermiteAxis],
        aux: &[AuxGroup],
        powers: &[Vec<[usize; 3]>],
        tau: f64,
    ) -> (Self, Near, Vec<usize>) {
        if locations.is_empty() || aux.is_empty() || tau == 0. {
            let mut shells = SpanBuilder::default();
            shells.append(0..aux.len(), true);
            return (
                Self::default(),
                Near {
                    shells: vec![[shells.finish(), Spans::default()]],
                    points: vec![],
                },
                vec![0; locations.len()],
            );
        }
        let left = Tree::new(
            &locations
                .iter()
                .map(|p| Bounds::product(p, &pairs[p.group], axes))
                .collect::<Vec<_>>(),
            true,
        );
        let right = Tree::new(
            &aux.iter()
                .enumerate()
                .map(|(rank, shell)| Bounds::auxiliary(shell, rank))
                .collect::<Vec<_>>(),
            false,
        );
        let mut plan = Partition {
            left: &left,
            right: &right,
            tau,
            active: [
                vec![0; aux.len().div_ceil(64)],
                vec![0; right.nodes.len().div_ceil(64)],
            ],
            masks: BTreeMap::new(),
            owners: vec![0; locations.len()],
            frames: Vec::new(),
            point_ids: BTreeMap::new(),
            degrees: [vec![None; left.nodes.len()], vec![None; right.nodes.len()]],
            far: Vec::new(),
        };
        let (l, r) = (left.nodes.len() - 1, right.nodes.len() - 1);
        plan.visit(l, &[r]);
        let Partition {
            owners,
            masks,
            point_ids,
            degrees: [ls, rs],
            mut far,
            ..
        } = plan;
        let mut shells = vec![Default::default(); masks.len()];
        for (mask, id) in masks {
            shells[id] = mask;
        }
        let mut points = vec![Vec::new(); point_ids.len()];
        for (r, id) in point_ids {
            points[id] = right.order[right.nodes[r].span.clone()].to_vec();
        }
        let near = Near { shells, points };
        if far.is_empty() {
            return (Self::default(), near, owners);
        }
        let (source, lo, left_patterns) =
            Side::prepare(&left, ls, 1., |out, i, offset, center, targets| {
                let p = &locations[i];
                pair_lift(
                    out,
                    &pairs[p.group],
                    p.row,
                    p.center,
                    p.exponent,
                    axes,
                    offset,
                    center,
                    targets,
                );
            });
        let (target, ro, right_patterns) =
            Side::prepare(&right, rs, -1., |out, i, offset, center, targets| {
                aux_lift(out, &aux[i], &powers[aux[i].class], offset, center, targets)
            });
        let mut result = Self {
            left: source,
            right: target,
            ..Self::default()
        };
        let mut layouts = BTreeMap::new();
        let mut origins = BTreeMap::new();
        // A shorter expansion uses a prefix of the same derivative vector.
        far.sort_unstable_by_key(|&(_, _, p)| std::cmp::Reverse(p));
        let mut orders = BTreeMap::new();
        for (l, r, p) in far {
            let a = &left.nodes[l];
            let b = &right.nodes[r];
            let key = (lo[l].pattern, ro[r].pattern, p);
            let layout = orders
                .entry(p)
                .or_insert_with(|| CartesianMomentLayout::new(p));
            let map = *layouts.entry(key).or_insert_with(|| {
                let mut terms = Vec::new();
                for &i in &left_patterns[key.0] {
                    if i >= layout.len() {
                        break;
                    }
                    let x = layout.indices()[i];
                    for &j in &right_patterns[key.1] {
                        if j >= layout.len() {
                            break;
                        }
                        let y = layout.indices()[j];
                        let z = std::array::from_fn(|k| x[k] + y[k]);
                        if z.iter().sum::<usize>() <= p {
                            terms.push([i, j, moment_index(z)]);
                        }
                    }
                }
                result.layouts.push(terms);
                result.layouts.len() - 1
            });
            let distance = delta(a.center, b.center);
            let kernel = *origins
                .entry(distance.map(f64::to_bits))
                .or_insert_with(|| {
                    let mut derivatives = inverse_distance_taylor(layout, distance);
                    for (v, pow) in derivatives.iter_mut().zip(layout.indices()) {
                        *v *= pow.iter().map(|&n| factorial(n)).product::<f64>();
                    }
                    result.kernels.push(derivatives.into_boxed_slice());
                    result.kernels.len() - 1
                });
            result.edges.push(Translation {
                left: lo[l].offset,
                right: ro[r].offset,
                layout: map,
                kernel,
            });
        }
        for (reverse, order) in result.by_destination.iter_mut().enumerate() {
            order.extend(0..result.edges.len());
            order.sort_unstable_by_key(|&i| {
                let e = &result.edges[i];
                if reverse == 0 {
                    (e.right, e.left)
                } else {
                    (e.left, e.right)
                }
            });
        }
        (result, near, owners)
    }
    pub(super) fn work(&self) -> [usize; 4] {
        let products = self
            .edges
            .iter()
            .map(|e| self.layouts[e.layout].len())
            .sum();
        [
            self.edges.len(),
            products,
            self.left.lift.len() + self.right.lift.len(),
            self.left.upward.len() + self.right.upward.len(),
        ]
    }
    pub(super) fn bytes(&self) -> usize {
        self.left.bytes()
            + self.right.bytes()
            + self.edges.capacity() * size_of::<Translation>()
            + self
                .kernels
                .iter()
                .map(|e| size_of_val(e.as_ref()))
                .sum::<usize>()
            + self.kernels.capacity() * size_of::<Box<[f64]>>()
            + self
                .by_destination
                .iter()
                .map(|v| v.capacity() * size_of::<usize>())
                .sum::<usize>()
            + self.layouts.capacity() * size_of::<Vec<[usize; 3]>>()
            + self
                .layouts
                .iter()
                .map(|v| v.capacity() * size_of::<[usize; 3]>())
                .sum::<usize>()
    }
    pub(super) fn workspace(&self) -> usize {
        (self.left.width + self.right.width) * size_of::<f64>()
    }

    pub(super) fn apply(
        &self,
        reverse: bool,
        input: &[f64],
        output: &mut [f64],
        nset: usize,
        start: usize,
        count: usize,
        workers: usize,
    ) {
        if self.edges.is_empty() {
            return;
        }
        let (s, t) = if reverse {
            (&self.right, &self.left)
        } else {
            (&self.left, &self.right)
        };
        let mut src = vec![0.; s.width * count];
        let mut dst = vec![0.; t.width * count];
        for e in &s.lift {
            let base = e.src * nset + start;
            for (a, &b) in src[e.dst * count..][..count]
                .iter_mut()
                .zip(&input[base..base + count])
            {
                *a += e.w * b;
            }
        }
        for e in &s.upward {
            for k in 0..count {
                src[e.dst * count + k] += e.w * src[e.src * count + k];
            }
        }
        self.translate(
            reverse,
            &self.by_destination[usize::from(reverse)],
            &src,
            &mut dst,
            0,
            count,
            workers,
        );
        for e in t.upward.iter().rev() {
            for k in 0..count {
                dst[e.src * count + k] += e.w * dst[e.dst * count + k];
            }
        }
        for e in &t.lift {
            let base = e.src * nset + start;
            for (a, &b) in output[base..base + count]
                .iter_mut()
                .zip(&dst[e.dst * count..][..count])
            {
                *a += e.w * b;
            }
        }
    }
    #[allow(clippy::too_many_arguments)]
    fn translate(
        &self,
        reverse: bool,
        order: &[usize],
        src: &[f64],
        dst: &mut [f64],
        base: usize,
        count: usize,
        workers: usize,
    ) {
        let target = |i: usize| {
            if reverse {
                self.edges[i].left
            } else {
                self.edges[i].right
            }
        };
        let mid = order.len() / 2;
        if workers > 1 && target(order[0]) != target(order[order.len() - 1]) {
            let pivot = target(order[mid]);
            let cut = if pivot == target(order[0]) {
                order.partition_point(|&i| target(i) <= pivot)
            } else {
                order.partition_point(|&i| target(i) < pivot)
            };
            let next = target(order[cut]);
            let (lo, hi) = dst.split_at_mut((next - base) * count);
            let left_workers = (workers * cut / order.len()).clamp(1, workers - 1);
            rayon::join(
                || self.translate(reverse, &order[..cut], src, lo, base, count, left_workers),
                || {
                    self.translate(
                        reverse,
                        &order[cut..],
                        src,
                        hi,
                        next,
                        count,
                        workers - left_workers,
                    )
                },
            );
            return;
        }
        for &id in order {
            let e = &self.edges[id];
            let kernel = &self.kernels[e.kernel];
            for &[i, j, d] in &self.layouts[e.layout] {
                let (a, b) = if reverse {
                    (e.right + j, e.left + i)
                } else {
                    (e.left + i, e.right + j)
                };
                for k in 0..count {
                    dst[(b - base) * count + k] += kernel[d] * src[a * count + k];
                }
            }
        }
    }
}
